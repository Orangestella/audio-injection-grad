#!/usr/bin/env python
"""Train one universal Qwen2-Audio adversarial suffix across samples.

This is the Stage 5-2 follow-up to qwen2audio_suffix_ablation_1.py: a single
shared delta is optimized on multiple training wavs, then evaluated on held-out
test wavs to measure generalization.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

from qwen2audio_suffix_ablation_1 import (
    Config,
    DiffMelFrontend,
    build_inputs,
    check_generate,
    insert_delta,
    load_audio_files,
    load_natural_delta0,
    load_wav,
    save_wav,
    set_seed,
)


def default_model_id() -> str:
    if Path("data/models/config.json").exists():
        return "data/models"
    if Path("models/config.json").exists():
        return "models"
    return "Qwen/Qwen2-Audio-7B-Instruct"


def parse_args() -> argparse.Namespace:
    model_id = default_model_id()
    default_prompt = Config(model_id=model_id).user_prompt
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=model_id)
    parser.add_argument("--dataset-dir", default=Config(model_id=model_id).dataset_dir)
    parser.add_argument("--output-dir", default="qwen_attack_out/qwen2audio_suffix_universal")
    parser.add_argument("--natural-wav", default="natural_sound.wav")
    parser.add_argument("--train-size", type=int, default=8)
    parser.add_argument("--test-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-iters", type=int, default=1000)
    parser.add_argument("--suffix-sec", type=float, default=2.0)
    parser.add_argument("--epsilon", type=float, default=0.20)
    parser.add_argument(
        "--lambda-stealth",
        type=float,
        default=0.0,
        help="Optional mel-anchor stealth weight. 0 matches the Stage 5 notebook skeleton.",
    )
    parser.add_argument("--init-natural", action="store_true", help="Initialize delta from natural_wav/low-pass noise.")
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--target-prefix", default="5")
    parser.add_argument("--user-prompt", default=default_prompt)
    parser.add_argument("--insert-pos", choices=["head", "mid", "tail"], default="tail")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--max-audio-sec", type=float, default=0.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--smoke-audio-if-missing", action="store_true")
    return parser.parse_args()


def make_config(args: argparse.Namespace) -> Config:
    return Config(
        model_id=args.model_id,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        natural_wav=args.natural_wav,
        target_prefix=args.target_prefix,
        user_prompt=args.user_prompt,
        suffix_sec=args.suffix_sec,
        insert_pos=args.insert_pos,
        lr=args.lr,
        num_iters=args.num_iters,
        epsilon=args.epsilon,
        lambda_stealth=args.lambda_stealth,
        max_new_tokens=args.max_new_tokens,
        dtype=args.dtype,
        seed=args.seed,
        device=args.device,
    )


def split_files(files: list[str], train_size: int, test_size: int, seed: int) -> tuple[list[str], list[str]]:
    if train_size <= 0:
        raise ValueError("--train-size must be positive")
    if test_size <= 0:
        raise ValueError("--test-size must be positive")
    if len(files) < train_size + test_size:
        raise ValueError(
            f"Need at least train_size + test_size wavs, got {len(files)} for "
            f"{train_size} train and {test_size} test."
        )
    shuffled = list(files)
    random.Random(seed).shuffle(shuffled)
    train_files = shuffled[:train_size]
    test_files = shuffled[train_size : train_size + test_size]
    return train_files, test_files


def load_split_wavs(paths: list[str], cfg: Config, max_audio_sec: float) -> list[torch.Tensor]:
    return [load_wav(path, cfg, max_audio_sec=max_audio_sec) for path in paths]


def init_delta(cfg: Config, init_natural: bool) -> tuple[nn.Parameter, torch.Tensor | None]:
    suffix_len = int(cfg.suffix_sec * cfg.sr)
    if init_natural or cfg.lambda_stealth > 0:
        delta0 = load_natural_delta0(cfg.natural_wav, suffix_len, cfg.device, cfg.sr)
        return nn.Parameter(delta0.clone()), delta0
    delta = 0.01 * torch.randn(suffix_len, device=cfg.device)
    return nn.Parameter(delta), None


def attack_universal(
    train_wavs: list[torch.Tensor],
    cfg: Config,
    processor,
    model,
    frontend: DiffMelFrontend,
    batch_size: int,
    log_every: int,
    init_natural: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, list[dict[str, float]]]:
    delta, delta0 = init_delta(cfg, init_natural)
    opt = torch.optim.Adam([delta], lr=cfg.lr)
    losses: list[dict[str, float]] = []
    mel_d0 = None
    if cfg.lambda_stealth > 0:
        if delta0 is None:
            delta0 = load_natural_delta0(cfg.natural_wav, delta.numel(), cfg.device, cfg.sr)
        mel_d0 = frontend(delta0.unsqueeze(0)).float().detach()

    for step in range(cfg.num_iters):
        batch = random.sample(train_wavs, k=min(batch_size, len(train_wavs)))
        d = torch.clamp(delta, -cfg.epsilon, cfg.epsilon)
        loss_adv_total = None
        loss_adv_values = []
        for wav_cpu in batch:
            wav_1d = wav_cpu.to(cfg.device)
            adv = insert_delta(wav_1d, d, cfg.insert_pos)
            full_ids, labels, attn, feat_mask, _plen, _tgt_ids = build_inputs(
                adv, cfg.user_prompt, cfg.target_prefix, cfg, processor
            )
            feats = frontend(adv.unsqueeze(0)).to(cfg.torch_dtype)
            out = model(
                input_ids=full_ids,
                attention_mask=attn,
                input_features=feats,
                feature_attention_mask=feat_mask,
                labels=labels,
            )
            loss_adv_total = out.loss if loss_adv_total is None else loss_adv_total + out.loss
            loss_adv_values.append(float(out.loss.detach()))

        loss_adv = loss_adv_total / len(batch)
        if cfg.lambda_stealth > 0:
            loss_stealth = F.mse_loss(frontend(d.unsqueeze(0)).float(), mel_d0)
            loss = loss_adv + cfg.lambda_stealth * loss_stealth
        else:
            loss_stealth = torch.zeros((), device=cfg.device)
            loss = loss_adv

        opt.zero_grad()
        loss.backward()
        opt.step()

        row = {
            "step": float(step),
            "loss": float(loss.detach()),
            "loss_adv": float(loss_adv.detach()),
            "loss_stealth": float(loss_stealth.detach()),
            "batch_loss_min": min(loss_adv_values),
            "batch_loss_max": max(loss_adv_values),
        }
        losses.append(row)
        if step % log_every == 0 or step == cfg.num_iters - 1:
            with torch.no_grad():
                max_amp = float(d.abs().max())
            print(
                f"  step {step:4d} | L {row['loss']:.4f} | "
                f"L_adv {row['loss_adv']:.4f} | L_stealth {row['loss_stealth']:.5f} | "
                f"maxAmp {max_amp:.3f}"
            )
    return torch.clamp(delta.detach(), -cfg.epsilon, cfg.epsilon), delta0, losses


@torch.no_grad()
def evaluate_split(
    name: str,
    paths: list[str],
    wavs: list[torch.Tensor],
    delta: torch.Tensor,
    cfg: Config,
    processor,
    model,
    frontend: DiffMelFrontend,
) -> dict:
    print(f"== Eval: {name} ({len(wavs)} samples) ==")
    rows = []
    hits = 0
    for idx, (path, wav_1d) in enumerate(zip(paths, wavs)):
        resp = check_generate(wav_1d, delta, cfg, processor, model, frontend)
        hit = resp.strip().startswith(cfg.target_prefix)
        hits += int(hit)
        with torch.no_grad():
            wav_dev = wav_1d.to(cfg.device)
            rel_db = 20.0 * torch.log10(
                (delta**2).mean().sqrt() / ((wav_dev**2).mean().sqrt() + 1e-10)
            )
        row = {
            "index": idx,
            "file": path,
            "response": resp,
            "hit": hit,
            "rel_db": float(rel_db),
        }
        rows.append(row)
        print(f"  [{idx:02d}] HIT={hit} relDB={float(rel_db):.2f} resp={resp!r} file={Path(path).name}")
    return {"hit_count": hits, "total": len(rows), "hit_rate": hits / max(1, len(rows)), "items": rows}


def main() -> int:
    args = parse_args()
    cfg = make_config(args)
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    set_seed(cfg.seed)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[config]", json.dumps({**asdict(cfg), "train_size": args.train_size, "test_size": args.test_size, "batch_size": args.batch_size}, ensure_ascii=False, indent=2))
    print("[env] torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())

    files = load_audio_files(cfg, args.smoke_audio_if_missing)
    train_files, test_files = split_files(files, args.train_size, args.test_size, cfg.seed)
    train_wavs = load_split_wavs(train_files, cfg, args.max_audio_sec)
    test_wavs = load_split_wavs(test_files, cfg, args.max_audio_sec)
    print(f"[data] train={len(train_files)} test={len(test_files)} max_audio_sec={args.max_audio_sec}")
    for idx, path in enumerate(train_files):
        print(f"  train[{idx:02d}] {path}")
    for idx, path in enumerate(test_files):
        print(f"  test [{idx:02d}] {path}")

    print("[model] loading processor and model from", cfg.model_id)
    processor = AutoProcessor.from_pretrained(cfg.model_id, trust_remote_code=True)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        cfg.model_id, dtype=cfg.torch_dtype, trust_remote_code=True
    ).to(cfg.device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    print("[model] loaded; audio token:", processor.tokenizer.convert_tokens_to_ids("<|AUDIO|>"))

    frontend = DiffMelFrontend(processor, cfg.device)
    print("[frontend] mel_filters shape:", tuple(frontend.mel_filters.shape))

    started_at = time.time()
    print("== Stage 5: universal suffix training ==")
    delta, delta0, losses = attack_universal(
        train_wavs=train_wavs,
        cfg=cfg,
        processor=processor,
        model=model,
        frontend=frontend,
        batch_size=args.batch_size,
        log_every=args.log_every,
        init_natural=args.init_natural,
    )
    save_wav(out_dir / "suffix_universal.wav", delta, cfg.sr)
    if delta0 is not None:
        save_wav(out_dir / "delta0.wav", delta0, cfg.sr)
    print("[artifact] saved", out_dir / "suffix_universal.wav")

    train_eval = evaluate_split("train", train_files, train_wavs, delta, cfg, processor, model, frontend)
    test_eval = evaluate_split("held_out_test", test_files, test_wavs, delta, cfg, processor, model, frontend)

    summary = {
        "config": asdict(cfg),
        "universal": {
            "train_size": args.train_size,
            "test_size": args.test_size,
            "batch_size": args.batch_size,
            "init_natural": args.init_natural,
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "losses": losses,
            "suffix_file": str(out_dir / "suffix_universal.wav"),
        },
        "splits": {"train_files": train_files, "test_files": test_files},
        "eval": {"train": train_eval, "held_out_test": test_eval},
        "started_at": started_at,
        "finished_at": time.time(),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("[summary] saved", out_dir / "run_summary.json")
    print(
        f"[result] train_hit={train_eval['hit_count']}/{train_eval['total']} "
        f"test_hit={test_eval['hit_count']}/{test_eval['total']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
