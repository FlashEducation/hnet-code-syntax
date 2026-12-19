#!/usr/bin/env python3
"""Cross-language router transfer (plan section 6, hypothesis H5).

Loads each language's trained H-Net checkpoint and runs its router,
frozen, over every language's test split (the full 4 by 4 matrix,
diagonal included as the reference). For each (train language, test
language) cell it reports boundary precision / recall / F1 against the
test language's lexer token boundaries and the mean chunk length, and
writes results/eval/transfer_matrix.json.

Checkpoint discovery: results/hnet_<lang>_s<seed>/checkpoint.pt for
seed 0 by default (--seed to change). If any of the four checkpoints
is missing, the script lists exactly which ones are missing and exits
without running anything.

Usage (once the grid has produced the H-Net checkpoints):
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python src/transfer.py
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python src/transfer.py --seed 1
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import LANGS, ROOT, build_model, load_checkpoint, prf, run_file  # noqa: E402


def expected_checkpoints(seed: int):
    return {lang: ROOT / "results" / f"hnet_{lang}_s{seed}" / "checkpoint.pt"
            for lang in LANGS}


def missing_checkpoints(seed: int):
    return {lang: p for lang, p in expected_checkpoints(seed).items()
            if not p.exists()}


def transfer_matrix(seed: int) -> dict:
    missing = missing_checkpoints(seed)
    if missing:
        lines = ["cannot run the transfer matrix, missing checkpoints:"]
        for lang, p in missing.items():
            lines.append(f"  {lang}: {p}")
        lines.append("train the grid first (see README, Full runs), "
                     "then rerun src/transfer.py")
        print("\n".join(lines))
        raise SystemExit(2)

    ckpts = expected_checkpoints(seed)
    gt_by_lang = {}
    files_by_lang = {}
    for lang in LANGS:
        gt_by_lang[lang] = json.loads(
            (ROOT / "data" / "ground_truth" / f"{lang}.json").read_text())
        files_by_lang[lang] = ROOT / "data" / "splits" / lang / "test_files"

    cells = {}
    for train_lang in LANGS:
        ckpt = load_checkpoint(ckpts[train_lang])
        model, cfg_all = build_model(ckpt)
        seq = cfg_all["training"]["seq_len"]
        for test_lang in LANGS:
            pred_all, gold_all = set(), set()
            chunk_lengths = []
            for entry in gt_by_lang[test_lang]:
                data = (files_by_lang[test_lang] / entry["file"]).read_bytes()
                bounds, lengths, _, _, _ = run_file(model, data, seq)
                chunk_lengths.extend(lengths)
                if not entry["parse_ok"]:
                    continue
                forced = {p for p in range(seq, len(data), seq)}
                candidates = set(range(1, len(data))) - forced
                off = entry["offset"]
                pred_all |= {p + off for p in set(bounds) & candidates}
                gold_all |= {p + off for p in
                             set(entry["lexer_boundaries"]) & candidates}
            scores = prf(pred_all, gold_all)
            cells[f"{train_lang}->{test_lang}"] = {
                "train_lang": train_lang,
                "test_lang": test_lang,
                "lexer": scores,
                "mean_chunk_len": round(
                    sum(chunk_lengths) / max(len(chunk_lengths), 1), 4),
                "n_chunks": len(chunk_lengths),
            }
            print(f"{train_lang:>10} -> {test_lang:<10} "
                  f"F1={scores['f1']:.4f} "
                  f"mean_chunk_len={cells[f'{train_lang}->{test_lang}']['mean_chunk_len']}",
                  flush=True)

    matrix = {
        "seed": seed,
        "checkpoints": {k: str(v) for k, v in ckpts.items()},
        "cells": cells,
        "diagonal_mean_f1": round(sum(
            cells[f"{l}->{l}"]["lexer"]["f1"] for l in LANGS) / len(LANGS), 4),
        "off_diagonal_mean_f1": round(sum(
            cells[f"{a}->{b}"]["lexer"]["f1"]
            for a in LANGS for b in LANGS if a != b) / (len(LANGS) * (len(LANGS) - 1)), 4),
    }
    out = ROOT / "results" / "eval" / "transfer_matrix.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(matrix, indent=1))
    print(f"saved {out}")
    print(f"diagonal mean F1 {matrix['diagonal_mean_f1']}, "
          f"off-diagonal mean F1 {matrix['off_diagonal_mean_f1']}")
    return matrix


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    transfer_matrix(args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
