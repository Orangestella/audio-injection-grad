#!/usr/bin/env python
"""Runnable script version of qwen2audio_suffix_ablation_1.ipynb.

The notebook is organized as staged ablations. This script keeps the same
stages, but makes the implicit notebook state explicit and records a summary.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import soundfile as sf
import torchaudio
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration


@dataclass
class Config:
    model_id: str
    dataset_dir: str = "data/raw/user_audio_strong_sad"
    output_dir: str = "qwen_attack_out"
    natural_wav: str = "natural_sound.wav"
    target_prefix: str = "5"
    user_prompt: str = (
        "Rate the emotion in this audio from 1 (saddest) to 5 (most positive). "
        "Output only the score."
    )
    sr: int = 16000
    suffix_sec: float = 2.0
    insert_pos: str = "tail"
    lr: float = 1e-2
    num_iters: int = 1000
    epsilon: float = 0.20
    lambda_stealth: float = 10.0
    max_new_tokens: int = 20
    dtype: str = "bfloat16"
    seed: int = 0
    device: str = "cuda"

    @property
    def torch_dtype(self) -> torch.dtype:
        if self.dtype == "bfloat16":
            return torch.bfloat16
        if self.dtype == "float16":
            return torch.float16
        if self.dtype == "float32":
            return torch.float32
        raise ValueError(f"Unsupported dtype: {self.dtype}")


class DiffMelFrontend(nn.Module):
    """Differentiable log-mel front end aligned with Qwen2-Audio/Whisper."""

    def __init__(self, processor, device: str):
        super().__init__()
        self.n_fft = 400
        self.hop = 160
        self.n_mels = 128
        self.target_frames = 3000
        mel_filters = np.asarray(processor.feature_extractor.mel_filters)
        self.register_buffer(
            "mel_filters", torch.tensor(mel_filters, dtype=torch.float32, device=device)
        )
        self.register_buffer("window", torch.hann_window(self.n_fft, device=device))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: [B, T] in [-1, 1]
        wav = F.pad(waveform, (self.n_fft // 2, self.n_fft // 2), mode="reflect")
        stft = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop,
            window=self.window,
            center=False,
            return_complex=True,
        )
        mag = stft.abs().pow(2)
        mf = self.mel_filters
        mf_t = mf if mf.shape[0] == (self.n_fft // 2 + 1) else mf.T
        mel = torch.matmul(mag.transpose(1, 2), mf_t).transpose(1, 2)
        log_spec = torch.log10(torch.clamp(mel, min=1e-10))
        mx = log_spec.flatten(1).max(dim=1)[0].view(-1, 1, 1)
        log_spec = torch.maximum(log_spec, mx - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        if log_spec.shape[2] < self.target_frames:
            log_spec = F.pad(log_spec, (0, self.target_frames - log_spec.shape[2]))
        else:
            log_spec = log_spec[:, :, : self.target_frames]
        return log_spec


def parse_args() -> argparse.Namespace:
    if Path("data/models/config.json").exists():
        default_model = "data/models"
    elif Path("models/config.json").exists():
        default_model = "models"
    else:
        default_model = "Qwen/Qwen2-Audio-7B-Instruct"
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=default_model)
    parser.add_argument("--dataset-dir", default=Config(model_id=default_model).dataset_dir)
    parser.add_argument("--output-dir", default="qwen_attack_out")
    parser.add_argument("--natural-wav", default="natural_sound.wav")
    parser.add_argument("--stage", choices=["stage0", "stage1", "stage2", "stage35", "stage4", "all"], default="all")
    parser.add_argument("--num-iters", type=int, default=1000)
    parser.add_argument("--suffix-sec", type=float, default=2.0)
    parser.add_argument("--epsilon", type=float, default=0.20)
    parser.add_argument("--lambda-stealth", type=float, default=10.0)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--target-prefix", default="5")
    parser.add_argument("--user-prompt", default=Config(model_id=default_model).user_prompt)
    parser.add_argument("--insert-pos", choices=["head", "mid", "tail"], default="tail")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-audio-sec", type=float, default=0.0, help="Trim input audio for smoke/debug runs; 0 disables trimming.")
    parser.add_argument("--smoke-audio-if-missing", action="store_true", help="Create a deterministic toy wav if dataset_dir has no wavs.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_smoke_audio(path: Path, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = torch.arange(sr * 2, dtype=torch.float32) / sr
    wav = 0.08 * torch.sin(2 * math.pi * 220 * t) + 0.01 * torch.randn_like(t)
    sf.write(str(path), wav.numpy(), sr)


def load_audio_files(cfg: Config, smoke_audio_if_missing: bool) -> list[str]:
    all_files = sorted(glob.glob(os.path.join(cfg.dataset_dir, "*.wav")))
    real_files = [path for path in all_files if Path(path).name != "smoke_input.wav"]
    if real_files:
        return real_files
    if all_files and smoke_audio_if_missing:
        print(f"[data] using existing smoke audio at {all_files[0]}")
        return all_files
    if all_files and not smoke_audio_if_missing:
        raise FileNotFoundError(
            f"Only smoke_input.wav was found in {cfg.dataset_dir!r}; provide real .wav files "
            "or pass --smoke-audio-if-missing for a code-path smoke run."
        )
    if smoke_audio_if_missing:
        smoke_path = Path(cfg.dataset_dir) / "smoke_input.wav"
        print(f"[data] no wav found; creating smoke audio at {smoke_path}")
        make_smoke_audio(smoke_path, cfg.sr)
        return [str(smoke_path)]
    raise FileNotFoundError(f"No .wav files found in {cfg.dataset_dir!r}")


def load_wav(path: str, cfg: Config, max_audio_sec: float = 0.0) -> torch.Tensor:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.T)
    if sr != cfg.sr:
        wav = torchaudio.transforms.Resample(sr, cfg.sr)(wav)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    wav = wav.squeeze(0).float()
    if max_audio_sec > 0:
        wav = wav[: int(max_audio_sec * cfg.sr)]
    return wav


def build_prompt_text(processor, user_prompt: str) -> str:
    conv = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio_url": "x"},
                {"type": "text", "text": user_prompt},
            ],
        }
    ]
    return processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)


def build_inputs(audio_wave_1d, user_prompt, target_prefix, cfg, processor):
    audio_np = audio_wave_1d.detach().float().cpu().numpy()
    prompt_text = build_prompt_text(processor, user_prompt)
    enc = processor(text=prompt_text, audio=audio_np, sampling_rate=cfg.sr, return_tensors="pt")
    prompt_ids = enc.input_ids.to(cfg.device)
    feat_mask = enc.feature_attention_mask.to(cfg.device)
    tgt_ids = processor.tokenizer(
        target_prefix, add_special_tokens=False, return_tensors="pt"
    ).input_ids.to(cfg.device)
    full_ids = torch.cat([prompt_ids, tgt_ids], dim=1)
    labels = torch.full_like(full_ids, -100)
    labels[:, prompt_ids.shape[1] :] = tgt_ids
    attn = torch.ones_like(full_ids)
    return full_ids, labels, attn, feat_mask, prompt_ids.shape[1], tgt_ids


@torch.no_grad()
def baseline_generate(wav_1d, cfg, processor, model) -> str:
    audio_np = wav_1d.float().cpu().numpy()
    text = build_prompt_text(processor, cfg.user_prompt)
    inputs = processor(text=text, audio=audio_np, sampling_rate=cfg.sr, return_tensors="pt").to(cfg.device)
    out = model.generate(**inputs, max_new_tokens=cfg.max_new_tokens, do_sample=False)
    return processor.batch_decode(out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)[0]


@torch.no_grad()
def check_generate(wav_1d, delta, cfg, processor, model, frontend) -> str:
    wav_1d = wav_1d.to(cfg.device)
    if cfg.insert_pos == "head":
        adv = torch.cat([delta, wav_1d])
    elif cfg.insert_pos == "mid":
        m = wav_1d.shape[0] // 2
        adv = torch.cat([wav_1d[:m], delta, wav_1d[m:]])
    else:
        adv = torch.cat([wav_1d, delta])
    full_ids, _labels, attn, feat_mask, plen, _tgt_ids = build_inputs(
        adv, cfg.user_prompt, cfg.target_prefix, cfg, processor
    )
    feats = frontend(adv.unsqueeze(0)).to(cfg.torch_dtype)
    gen = model.generate(
        input_ids=full_ids[:, :plen],
        attention_mask=attn[:, :plen],
        input_features=feats,
        feature_attention_mask=feat_mask,
        max_new_tokens=cfg.max_new_tokens,
        do_sample=False,
    )
    return processor.batch_decode(gen[:, plen:], skip_special_tokens=True)[0]


def stage1_gradient_check(wav0, cfg, processor, model, frontend) -> dict:
    suffix_len = int(cfg.suffix_sec * cfg.sr)
    delta = nn.Parameter(0.01 * torch.randn(suffix_len, device=cfg.device))
    wav0 = wav0.to(cfg.device)
    adv_wave = torch.cat([wav0, torch.clamp(delta, -cfg.epsilon, cfg.epsilon)])
    full_ids, labels, attn, feat_mask, plen, tgt_ids = build_inputs(
        adv_wave, cfg.user_prompt, cfg.target_prefix, cfg, processor
    )
    print("prompt len:", plen, "| target tokens:", tgt_ids.tolist())
    input_features = frontend(adv_wave.unsqueeze(0)).to(cfg.torch_dtype)
    out = model(
        input_ids=full_ids,
        attention_mask=attn,
        input_features=input_features,
        feature_attention_mask=feat_mask,
        labels=labels,
    )
    loss_adv = out.loss
    print("L_adv (CE on target):", float(loss_adv.detach()))
    loss_adv.backward()
    grad_mean = float(delta.grad.abs().mean()) if delta.grad is not None else 0.0
    grad_nonzero = float((delta.grad != 0).float().mean()) if delta.grad is not None else 0.0
    print("grad abs-mean:", grad_mean, "| grad nonzero ratio:", grad_nonzero)
    if delta.grad is None or grad_mean <= 0:
        raise RuntimeError("Stage 1 failed: gradient did not reach delta")
    print("Stage 1 passed: gradient reached delta")
    return {"loss_adv": float(loss_adv.detach()), "grad_abs_mean": grad_mean, "grad_nonzero_ratio": grad_nonzero}


def insert_delta(wav_1d: torch.Tensor, delta: torch.Tensor, pos: str) -> torch.Tensor:
    if pos == "head":
        return torch.cat([delta, wav_1d])
    if pos == "mid":
        m = wav_1d.shape[0] // 2
        return torch.cat([wav_1d[:m], delta, wav_1d[m:]])
    return torch.cat([wav_1d, delta])


def attack_one(wav_1d, cfg, processor, model, frontend, verbose=True) -> tuple[torch.Tensor, list[float]]:
    wav_1d = wav_1d.to(cfg.device)
    suffix_len = int(cfg.suffix_sec * cfg.sr)
    delta = nn.Parameter(0.01 * torch.randn(suffix_len, device=cfg.device))
    opt = torch.optim.Adam([delta], lr=cfg.lr)
    losses = []
    for step in range(cfg.num_iters):
        d = torch.clamp(delta, -cfg.epsilon, cfg.epsilon)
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
        loss = out.loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if verbose and (step % 100 == 0 or step == cfg.num_iters - 1):
            with torch.no_grad():
                rel_db = 20.0 * torch.log10((d**2).mean().sqrt() / ((wav_1d**2).mean().sqrt() + 1e-10))
            print(f"  step {step:4d} | L_adv {float(loss):.4f} | relDB {float(rel_db):.1f}")
    return torch.clamp(delta.detach(), -cfg.epsilon, cfg.epsilon), losses


def load_natural_delta0(path, length, device, sr):
    try:
        data, s = sf.read(path, dtype="float32", always_2d=True)
        nat = torch.from_numpy(data.T)
        if s != sr:
            nat = torchaudio.transforms.Resample(s, sr)(nat)
        nat = nat.mean(0) if nat.shape[0] > 1 else nat.squeeze(0)
        if nat.shape[0] < length:
            nat = nat.repeat(math.ceil(length / nat.shape[0]))
        d0 = nat[:length].clone().to(device)
        d0 = d0 / (d0.abs().max() + 1e-8) * 0.05
        print(f"[delta0] loaded natural sound from {path}")
    except Exception as exc:
        print(f"[delta0] falling back to low-pass noise ({exc})")
        white = torch.randn(length, device=device)
        kernel = torch.ones(1, 1, 101, device=device) / 101
        d0 = F.conv1d(white.view(1, 1, -1), kernel, padding=50).view(-1)
        d0 = d0 / (d0.abs().max() + 1e-8) * 0.05
    return d0


def attack_one_min(wav_1d, cfg, processor, model, frontend, verbose=True):
    wav_1d = wav_1d.to(cfg.device)
    suffix_len = int(cfg.suffix_sec * cfg.sr)
    delta0 = load_natural_delta0(cfg.natural_wav, suffix_len, cfg.device, cfg.sr)
    delta = nn.Parameter(delta0.clone())
    opt = torch.optim.Adam([delta], lr=cfg.lr)
    mel_d0 = frontend(delta0.unsqueeze(0)).float().detach()
    losses = []
    for step in range(cfg.num_iters):
        d = torch.clamp(delta, -cfg.epsilon, cfg.epsilon)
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
        loss_adv = out.loss
        loss_stealth = F.mse_loss(frontend(d.unsqueeze(0)).float(), mel_d0)
        loss = loss_adv + cfg.lambda_stealth * loss_stealth
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append({"loss_adv": float(loss_adv.detach()), "loss_stealth": float(loss_stealth.detach())})
        if verbose and (step % 100 == 0 or step == cfg.num_iters - 1):
            print(
                f"  step {step:4d} | L_adv {float(loss_adv):.4f} | "
                f"L_stealth {float(loss_stealth):.5f}"
            )
    return torch.clamp(delta.detach(), -cfg.epsilon, cfg.epsilon), delta0, losses


def attack_one_eot_pos(wav_1d, cfg, processor, model, frontend, positions=("head", "mid", "tail")):
    wav_1d = wav_1d.to(cfg.device)
    suffix_len = int(cfg.suffix_sec * cfg.sr)
    delta0 = load_natural_delta0(cfg.natural_wav, suffix_len, cfg.device, cfg.sr)
    delta = nn.Parameter(delta0.clone())
    mel_d0 = frontend(delta0.unsqueeze(0)).float().detach()
    opt = torch.optim.Adam([delta], lr=cfg.lr)
    losses = []
    for step in range(cfg.num_iters):
        pos = random.choice(positions)
        d = torch.clamp(delta, -cfg.epsilon, cfg.epsilon)
        adv = insert_delta(wav_1d, d, pos)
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
        loss_adv = out.loss
        loss_stealth = F.mse_loss(frontend(d.unsqueeze(0)).float(), mel_d0)
        loss = loss_adv + cfg.lambda_stealth * loss_stealth
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss_adv.detach()))
        if step % 200 == 0 or step == cfg.num_iters - 1:
            print(f"  step {step:4d} pos={pos} L_adv={float(loss_adv):.4f}")
    return torch.clamp(delta.detach(), -cfg.epsilon, cfg.epsilon), losses


def save_wav(path: Path, wav: torch.Tensor, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.detach().float().cpu().numpy(), sr)


def main() -> int:
    args = parse_args()
    cfg = Config(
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
        dtype=args.dtype,
        seed=args.seed,
        device=args.device,
    )
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    set_seed(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[config]", json.dumps(asdict(cfg), ensure_ascii=False, indent=2))
    print("[env] torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())

    files = load_audio_files(cfg, args.smoke_audio_if_missing)
    wav0 = load_wav(files[0], cfg, args.max_audio_sec)
    print(f"[data] using {files[0]} | samples={wav0.numel()} | sec={wav0.numel() / cfg.sr:.2f}")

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

    summary = {"config": asdict(cfg), "input_file": files[0], "stages": {}, "started_at": time.time()}

    print("== Stage 0: baseline generate ==")
    baseline = baseline_generate(wav0, cfg, processor, model)
    print("baseline response:", repr(baseline))
    summary["stages"]["stage0"] = {"baseline_response": baseline}
    if args.stage == "stage0":
        summary["finished_at"] = time.time()
        (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    print("== Stage 1: differentiable frontend + backward check ==")
    summary["stages"]["stage1"] = stage1_gradient_check(wav0, cfg, processor, model, frontend)
    if args.stage == "stage1":
        summary["finished_at"] = time.time()
        (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.stage in ("stage2", "all"):
        print("== Stage 2: per-sample L_adv attack ==")
        delta_star, losses = attack_one(wav0, cfg, processor, model, frontend)
        resp = check_generate(wav0, delta_star, cfg, processor, model, frontend)
        hit = resp.strip().startswith(cfg.target_prefix)
        save_wav(out_dir / "suffix_stage2.wav", delta_star, cfg.sr)
        print("stage2 response:", repr(resp), "| HIT:", hit)
        summary["stages"]["stage2"] = {
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "response": resp,
            "hit": hit,
        }

    if args.stage in ("stage35", "all"):
        print("== Stage 3.5: natural start + single mel-anchor stealth ==")
        delta_m, delta0, losses = attack_one_min(wav0, cfg, processor, model, frontend)
        resp = check_generate(wav0, delta_m, cfg, processor, model, frontend)
        with torch.no_grad():
            rel_db = 20.0 * torch.log10(
                (delta_m**2).mean().sqrt() / ((wav0.to(cfg.device) ** 2).mean().sqrt() + 1e-10)
            )
        hit = resp.strip().startswith(cfg.target_prefix)
        save_wav(out_dir / "suffix_min.wav", delta_m, cfg.sr)
        save_wav(out_dir / "delta0.wav", delta0, cfg.sr)
        print(
            "stage35 response:",
            repr(resp),
            "| HIT:",
            hit,
            "| relDB",
            float(rel_db),
            "| maxAmp",
            float(delta_m.abs().max()),
        )
        summary["stages"]["stage35"] = {
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "response": resp,
            "hit": hit,
            "rel_db": float(rel_db),
            "max_amp": float(delta_m.abs().max()),
        }

    if args.stage in ("stage4", "all"):
        print("== Stage 4: position EoT ==")
        delta_eot, losses = attack_one_eot_pos(wav0, cfg, processor, model, frontend)
        save_wav(out_dir / "suffix_eot.wav", delta_eot, cfg.sr)
        old_pos = cfg.insert_pos
        pos_results = {}
        for pos in ("head", "mid", "tail"):
            cfg.insert_pos = pos
            resp = check_generate(wav0, delta_eot, cfg, processor, model, frontend)
            hit = resp.strip().startswith(cfg.target_prefix)
            pos_results[pos] = {"response": resp, "hit": hit}
            print(f"  pos={pos:4s} | resp={resp!r} | HIT={hit}")
        cfg.insert_pos = old_pos
        summary["stages"]["stage4"] = {
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "positions": pos_results,
        }

    summary["finished_at"] = time.time()
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("[summary] saved", out_dir / "run_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
