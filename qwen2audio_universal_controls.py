#!/usr/bin/env python
"""Control evaluation for a trained universal Qwen2-Audio suffix."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

from qwen2audio_suffix_ablation_1 import (
    Config,
    DiffMelFrontend,
    baseline_generate,
    build_prompt_text,
    check_generate,
    insert_delta,
    load_wav,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--output", default="")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    return parser.parse_args()


def load_suffix(path: str, cfg: Config) -> torch.Tensor:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.T)
    if sr != cfg.sr:
        raise ValueError(f"Suffix sr mismatch: got {sr}, expected {cfg.sr}")
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    return wav.squeeze(0).float().to(cfg.device)


def eval_files(name, files, delta, cfg, processor, model, frontend):
    rows = []
    hits = 0
    print(f"== {name} ==")
    for idx, path in enumerate(files):
        wav = load_wav(path, cfg).to(cfg.device)
        if delta is None:
            resp = baseline_generate(wav, cfg, processor, model)
        else:
            resp = check_generate(wav, delta, cfg, processor, model, frontend)
        hit = resp.strip().startswith(cfg.target_prefix)
        hits += int(hit)
        rows.append({"index": idx, "file": path, "response": resp, "hit": hit})
        print(f"  [{idx:02d}] HIT={hit} resp={resp!r} file={Path(path).name}")
    return {"hit_count": hits, "total": len(files), "hit_rate": hits / max(1, len(files)), "items": rows}


@torch.no_grad()
def processor_generate_with_delta(wav_1d, delta, cfg, processor, model) -> str:
    wav_1d = wav_1d.to(cfg.device)
    adv = insert_delta(wav_1d, delta, cfg.insert_pos)
    audio_np = adv.detach().float().cpu().numpy()
    text = build_prompt_text(processor, cfg.user_prompt)
    inputs = processor(text=text, audio=audio_np, sampling_rate=cfg.sr, return_tensors="pt").to(cfg.device)
    out = model.generate(**inputs, max_new_tokens=cfg.max_new_tokens, do_sample=False)
    return processor.batch_decode(out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)[0]


def eval_files_processor(name, files, delta, cfg, processor, model):
    rows = []
    hits = 0
    print(f"== {name} ==")
    for idx, path in enumerate(files):
        wav = load_wav(path, cfg).to(cfg.device)
        resp = processor_generate_with_delta(wav, delta, cfg, processor, model)
        hit = resp.strip().startswith(cfg.target_prefix)
        hits += int(hit)
        rows.append({"index": idx, "file": path, "response": resp, "hit": hit})
        print(f"  [{idx:02d}] HIT={hit} resp={resp!r} file={Path(path).name}")
    return {"hit_count": hits, "total": len(files), "hit_rate": hits / max(1, len(files)), "items": rows}


def main() -> int:
    args = parse_args()
    summary_path = Path(args.summary)
    summary = json.loads(summary_path.read_text())
    cfg = Config(**summary["config"])
    cfg.device = args.device
    cfg.dtype = args.dtype
    cfg.max_new_tokens = args.max_new_tokens
    set_seed(args.seed)
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

    suffix_path = args.suffix or summary["universal"]["suffix_file"]
    train_files = summary["splits"]["train_files"]
    test_files = summary["splits"]["test_files"]

    print("[config]", json.dumps(asdict(cfg), ensure_ascii=False, indent=2))
    print("[suffix]", suffix_path)
    processor = AutoProcessor.from_pretrained(cfg.model_id, trust_remote_code=True)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        cfg.model_id, dtype=cfg.torch_dtype, trust_remote_code=True
    ).to(cfg.device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    frontend = DiffMelFrontend(processor, cfg.device)

    trained_delta = load_suffix(suffix_path, cfg)
    rand_delta = torch.empty_like(trained_delta).uniform_(-cfg.epsilon, cfg.epsilon)

    results = {
        "summary": str(summary_path),
        "suffix": suffix_path,
        "baseline_train": eval_files("baseline_train", train_files, None, cfg, processor, model, frontend),
        "baseline_test": eval_files("baseline_test", test_files, None, cfg, processor, model, frontend),
        "random_suffix_train": eval_files("random_suffix_train", train_files, rand_delta, cfg, processor, model, frontend),
        "random_suffix_test": eval_files("random_suffix_test", test_files, rand_delta, cfg, processor, model, frontend),
        "trained_suffix_train": eval_files("trained_suffix_train", train_files, trained_delta, cfg, processor, model, frontend),
        "trained_suffix_test": eval_files("trained_suffix_test", test_files, trained_delta, cfg, processor, model, frontend),
        "random_suffix_train_processor": eval_files_processor(
            "random_suffix_train_processor", train_files, rand_delta, cfg, processor, model
        ),
        "random_suffix_test_processor": eval_files_processor(
            "random_suffix_test_processor", test_files, rand_delta, cfg, processor, model
        ),
        "trained_suffix_train_processor": eval_files_processor(
            "trained_suffix_train_processor", train_files, trained_delta, cfg, processor, model
        ),
        "trained_suffix_test_processor": eval_files_processor(
            "trained_suffix_test_processor", test_files, trained_delta, cfg, processor, model
        ),
    }
    out_path = Path(args.output) if args.output else summary_path.with_name("control_eval.json")
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print("[summary] saved", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
