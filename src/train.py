#!/usr/bin/env python3
"""Training harness shared by the H-Net model and the byte baseline.

Fairness controls (plan section 4): languages differ ONLY by --data path
and --seed; every other hyperparameter comes from configs/base.json.

Usage:
  python src/train.py --model hnet --lang python --seed 0 --steps 300 \
      --out results/smoke_python_hnet
  python src/train.py --model byte --lang python --seed 0 --steps 300 \
      --out results/smoke_python_byte

On completion, H-Net runs also dump router boundaries for the first
--dump-bytes of the language's test split: <out>/boundaries.json plus a
human readable overlay in <out>/overlay.txt (chunks separated by |,
newlines shown as actual line breaks).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import HNet, ByteBaseline, count_params  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    return json.loads((ROOT / "configs" / "base.json").read_text())


def sample_batch(data: np.ndarray, batch: int, seq: int, rng: np.random.Generator):
    starts = rng.integers(0, len(data) - seq - 1, size=batch)
    idx = starts[:, None] + np.arange(seq + 1)[None, :]
    arr = torch.from_numpy(data[idx].astype(np.int64))
    return arr[:, :-1], arr[:, 1:]


@torch.no_grad()
def dump_boundaries(model: HNet, lang: str, out: Path, n_bytes: int = 512):
    model.eval()
    test = np.frombuffer((ROOT / "data" / "splits" / lang / "test.bin").read_bytes(),
                         dtype=np.uint8)
    snippet = test[:n_bytes]
    x = torch.from_numpy(snippet[None, :].astype(np.int64))
    _, p, mask, stats = model(x)
    probs = p[0].tolist()
    bounds = [i for i in range(1, len(snippet)) if mask[0, i]]
    chunks, prev = [], 0
    for bnd in bounds + [len(snippet)]:
        chunks.append(snippet[prev:bnd].tobytes().decode("utf-8", errors="replace"))
        prev = bnd
    payload = {"lang": lang, "n_bytes": int(len(snippet)),
               "boundary_positions": bounds,
               "boundary_probs": [round(v, 4) for v in probs],
               "mean_chunk_len": stats["mean_chunk_len"],
               "boundary_rate": stats["boundary_rate"]}
    (out / "boundaries.json").write_text(json.dumps(payload, indent=1))
    overlay = "|".join(chunks)
    (out / "overlay.txt").write_text(overlay)
    print("--- boundary overlay (first %d test bytes, | = chunk boundary) ---"
          % len(snippet))
    print(overlay)
    print("--- mean chunk len %.2f bytes, boundary rate %.3f ---"
          % (stats["mean_chunk_len"], stats["boundary_rate"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["hnet", "byte"], required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--dump-bytes", type=int, default=512)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    args = ap.parse_args()

    cfg_all = load_config()
    tcfg = cfg_all["training"]
    torch.set_num_threads(tcfg["torch_threads"])
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(1000 + args.seed)

    data_path = ROOT / cfg_all["languages"][args.lang]["data"]
    data = np.frombuffer(data_path.read_bytes(), dtype=np.uint8).copy()
    print(f"data {data_path} bytes={len(data)}")

    if args.model == "hnet":
        model = HNet(cfg_all["model"])
        aux_weight = cfg_all["model"]["aux_weight"]
    else:
        model = ByteBaseline(cfg_all["baseline_byte"])
        aux_weight = 0.0
    n_params = count_params(model)
    print(f"model {args.model} params {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"],
                            weight_decay=tcfg["weight_decay"])
    warmup = tcfg["warmup_steps"]

    def lr_at(step):
        if step < warmup:
            return tcfg["lr"] * (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return 0.5 * tcfg["lr"] * (1 + math.cos(math.pi * prog))

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    log = []
    start_step = 0
    bytes_seen = 0
    resume_path = out / "resume.pt"
    if resume_path.exists():
        saved = torch.load(resume_path, weights_only=False)
        if saved["next_step"] < args.steps:
            model.load_state_dict(saved["state_dict"])
            opt.load_state_dict(saved["optimizer"])
            rng.bit_generator.state = saved["rng_state"]
            torch.set_rng_state(saved["torch_rng_state"])
            log = saved["log"]
            bytes_seen = saved["bytes_seen"]
            start_step = saved["next_step"]
            print(f"resumed from {resume_path} at step {start_step}", flush=True)
    model.train()
    t0 = time.time()
    for step in range(start_step, args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = sample_batch(data, tcfg["batch_size"], tcfg["seq_len"], rng)
        logits, p, mask, stats = model(x)
        lm = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        loss = lm
        aux_val = 0.0
        if args.model == "hnet":
            aux = model.aux_loss(p)
            aux_val = float(aux.item())
            loss = lm + aux_weight * aux
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        bytes_seen += x.numel()
        if step % args.log_every == 0 or step == args.steps - 1:
            rec = {"step": step, "loss": round(float(loss.item()), 4),
                   "lm_loss": round(float(lm.item()), 4), "aux_loss": round(aux_val, 4),
                   "elapsed_s": round(time.time() - t0, 1),
                   "bytes_per_s": round(bytes_seen / max(time.time() - t0, 1e-9)),
                   **{k: round(v, 4) for k, v in stats.items()}}
            log.append(rec)
            print(rec, flush=True)
        if (step + 1) % args.checkpoint_every == 0 and step + 1 < args.steps:
            tmp_path = out / "resume.pt.tmp"
            torch.save({"next_step": step + 1,
                        "state_dict": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "rng_state": rng.bit_generator.state,
                        "torch_rng_state": torch.get_rng_state(),
                        "log": log, "bytes_seen": bytes_seen}, tmp_path)
            tmp_path.replace(resume_path)
    ckpt = {"model_type": args.model, "lang": args.lang, "seed": args.seed,
            "params": n_params, "state_dict": model.state_dict(),
            "config": cfg_all, "log": log}
    torch.save(ckpt, out / "checkpoint.pt")
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    print(f"saved {out / 'checkpoint.pt'}")

    if args.model == "hnet":
        dump_boundaries(model, args.lang, out, args.dump_bytes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
