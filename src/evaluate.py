#!/usr/bin/env python3
"""Evaluation harness (plan phase 4): the five measures for one run.

Loads a trained checkpoint, runs it over that language's TEST split file
by file (data/splits/<lang>/test_files/, the same files the ground truth
in data/ground_truth/<lang>.json was extracted from), and writes one
JSON with all five measures from plan section 5 to
results/eval/<run_name>.json, plus a boundary dump
(<run_name>.boundaries.json) and a text overlay (<run_name>.overlay.txt)
for the figures.

Measures:
  1. Boundary alignment: precision / recall / F1 of learned boundaries
     against lexer token boundaries and against AST node boundaries,
     plus a random-at-the-same-rate baseline (analytic expectations) and
     a whitespace-only baseline, plus a breakdown of predicted boundaries
     by what precedes them (keyword, identifier, operator, bracket,
     semicolon, newline, indentation change, whitespace, other).
  2. Chunk lengths: mean, median, p90, max, histogram, chunks per line.
  3. Compression: bytes per chunk and the sequence reduction factor,
     plus BPE bytes per token when a trained BPE tokenizer exists
     (src/bpe_baseline.py). BPE bits per byte is not applicable without
     a BPE language model; the BPE next-byte comparison in the plan is
     carried by the byte baseline runs, and the eval JSON says so.
  4. Efficiency: inference throughput measured during the eval pass,
     and training throughput read back from the checkpoint's train log.
  5. Next-byte prediction: bits per byte on the test split.

Windowing: each file is processed in non-overlapping windows of
seq_len bytes (the training configuration), batched 16 at a time. The
router is forced to place a boundary at every window start (position 0
of each window) by construction, so window-start cut positions are
excluded from the alignment candidate set on both the predicted and the
gold side; chunk length statistics keep them, because that is how the
model actually segments the stream. Files whose parse failed in the
ground truth are included in bits-per-byte and chunk statistics but
excluded from alignment scoring, and the counts are reported.

Usage:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python src/evaluate.py \
      --run results/smoke_python_hnet
  # or: --checkpoint results/hnet_python_s0/checkpoint.pt
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import HNet, ByteBaseline  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LANGS = ["python", "javascript", "csharp", "java"]

KEYWORDS = {
    "python": set(
        "False None True and as assert async await break class continue "
        "def del elif else except finally for from global if import in is "
        "lambda nonlocal not or pass raise return try while with yield".split()),
    "javascript": set(
        "break case catch class const continue debugger default delete do "
        "else export extends false finally for function if import in "
        "instanceof new return super switch this throw true try typeof "
        "var void while with yield let static await async of null "
        "undefined get set".split()),
    "csharp": set(
        "abstract as base bool break byte case catch char checked class "
        "const continue decimal default delegate do double else enum event "
        "explicit extern false finally fixed float for foreach goto if "
        "implicit in int interface internal is lock long namespace new "
        "null object operator out override params private protected "
        "public readonly record ref return sbyte sealed short sizeof "
        "stackalloc static string struct switch this throw true try "
        "typeof uint ulong unchecked unsafe ushort using var virtual "
        "void volatile while get set init".split()),
    "java": set(
        "abstract assert boolean break byte case catch char class const "
        "continue default do double else enum extends final finally "
        "float for goto if implements import instanceof int interface "
        "long native new package private protected public return short "
        "static strictfp super switch synchronized this throw throws "
        "transient try void volatile while var record sealed permits "
        "true false null yield".split()),
}

WORD_BYTES = set(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_$")
OPERATOR_BYTES = set(b"+-*/%=<>!&|.:,?@#~^")
BRACKET_BYTES = set(b"()[]{}")


def load_checkpoint(ckpt_path: Path):
    return torch.load(ckpt_path, map_location="cpu", weights_only=False)


def build_model(ckpt: dict):
    cfg_all = ckpt["config"]
    if ckpt["model_type"] == "hnet":
        model = HNet(cfg_all["model"])
    else:
        model = ByteBaseline(cfg_all["baseline_byte"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg_all


def make_windows(data: bytes, seq: int):
    """Non-overlapping windows: (input, n_input, n_targets, start).

    Windows are NOT padded: the final window of a file keeps its true
    length, so the router's top-k selection scales with the real byte
    count instead of spreading over zero padding (padding measurably
    inflated mean chunk length in the first validation pass)."""
    n = len(data)
    arr = np.frombuffer(data, dtype=np.uint8)
    windows = []
    for s in range(0, n, seq):
        inp = arr[s:s + seq]
        n_input = len(inp)
        n_targets = min(seq, n - s - 1) if n - s - 1 > 0 else 0
        windows.append((torch.from_numpy(inp.astype(np.int64))[None], n_input,
                        n_targets, s))
    return windows


@torch.no_grad()
def run_file(model, data: bytes, seq: int, batch: int = 16):
    """One file through the model.

    Returns (boundaries, chunk_lengths, ce_sum, n_targets, infer_seconds)
    where boundaries are file-relative cut positions (0 < p < n) from the
    router mask, including the forced window-start positions, and ce_sum
    is the summed next-byte cross entropy in nats over n_targets bytes.
    """
    windows = make_windows(data, seq)
    # batch only equal-length windows together (full windows in batches
    # of `batch`; a short final window runs on its own at true length)
    groups = []
    full = [w for w in windows if w[1] == seq]
    short = [w for w in windows if w[1] != seq]
    for i in range(0, len(full), batch):
        groups.append(full[i:i + batch])
    groups.extend([w] for w in short)
    boundaries = []
    chunk_lengths = []
    ce_sum = 0.0
    n_targets = 0
    infer_s = 0.0
    for group in groups:
        x = torch.cat([w[0] for w in group], dim=0)
        t0 = time.perf_counter()
        logits, _, mask, _ = model(x)
        infer_s += time.perf_counter() - t0
        tgt_full = np.frombuffer(data, dtype=np.uint8)
        for j, (_, n_input, n_tg, s) in enumerate(group):
            if n_tg > 0:
                tgt = torch.from_numpy(
                    tgt_full[s + 1:s + 1 + n_tg].astype(np.int64))
                ce = F.cross_entropy(logits[j, :n_tg], tgt, reduction="sum")
                ce_sum += float(ce.item())
                n_targets += n_tg
            if mask is not None:
                m = mask[j, :n_input].tolist()
                prev = 0
                for pos in range(1, n_input):
                    if m[pos]:
                        boundaries.append(s + pos)
                        chunk_lengths.append(pos - prev)
                        prev = pos
                chunk_lengths.append(n_input - prev)
    return boundaries, chunk_lengths, ce_sum, n_targets, infer_s


def prf(pred: set, gold: set):
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4),
            "f1": round(f1, 4), "n_pred": len(pred), "n_gold": len(gold),
            "n_true_positive": tp}


def random_baseline(n_pred: int, gold: set, n_candidates: int):
    """Analytic expectations for n_pred boundaries placed uniformly at
    random over the candidate positions: E[precision] = gold density,
    E[recall] = n_pred / n_candidates."""
    if n_candidates == 0 or not gold:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                "n_pred": n_pred, "n_gold": len(gold)}
    p = len(gold) / n_candidates
    r = n_pred / n_candidates
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4),
            "f1": round(f1, 4), "n_pred": n_pred, "n_gold": len(gold)}


def classify_preceding(data: bytes, p: int, lang: str) -> str:
    """What precedes a boundary at cut position p, from the raw bytes.

    The ground truth files carry boundary offsets only (no token types),
    so this is a byte-level classifier with per-language keyword sets.
    Categories are mutually exclusive, checked in the order below.
    """
    prev = data[p - 1]
    if prev == 0x0A:  # newline: distinguish an indentation change
        def indent_of(line_start: int) -> int:
            k = line_start
            while k < len(data) and data[k] in (0x20, 0x09):
                k += 1
            return k - line_start
        new_indent = indent_of(p)
        prev_nl = data.rfind(b"\n", 0, p - 1)
        prev_line_start = prev_nl + 1 if prev_nl >= 0 else 0
        old_indent = indent_of(prev_line_start)
        return "indentation_change" if new_indent != old_indent else "newline"
    if prev == 0x3B:  # ;
        return "semicolon"
    if prev in BRACKET_BYTES:
        return "bracket"
    if prev in WORD_BYTES:
        k = p - 1
        while k >= 0 and data[k] in WORD_BYTES:
            k -= 1
        word = data[k + 1:p].decode("ascii", errors="ignore")
        if word.isdigit():
            return "other"
        return "keyword" if word in KEYWORDS[lang] else "identifier"
    if prev in (0x20, 0x09):
        return "whitespace"
    if prev in OPERATOR_BYTES:
        return "operator"
    return "other"


def length_hist(lengths):
    buckets = {"1": 0, "2": 0, "3": 0, "4": 0, "5": 0, "6": 0, "7": 0,
               "8": 0, "9-12": 0, "13-16": 0, "17-24": 0, "25-32": 0,
               "33+": 0}
    for length in lengths:
        if length <= 8:
            buckets[str(length)] += 1
        elif length <= 12:
            buckets["9-12"] += 1
        elif length <= 16:
            buckets["13-16"] += 1
        elif length <= 24:
            buckets["17-24"] += 1
        elif length <= 32:
            buckets["25-32"] += 1
        else:
            buckets["33+"] += 1
    return buckets


def evaluate_run(run_name: str, ckpt_path: Path, max_files: int = 0,
                 out_dir: Path = None) -> dict:
    ckpt = load_checkpoint(ckpt_path)
    lang = ckpt["lang"]
    model, cfg_all = build_model(ckpt)
    seq = cfg_all["training"]["seq_len"]
    is_hnet = ckpt["model_type"] == "hnet"

    gt = json.loads((ROOT / "data" / "ground_truth" / f"{lang}.json").read_text())
    files_dir = ROOT / "data" / "splits" / lang / "test_files"
    if max_files:
        gt = gt[:max_files]

    pred_all, gold_lexer_all, gold_ast_all = set(), set(), set()
    breakdown = {}
    chunk_lengths = []
    ce_sum, n_targets, infer_s, total_bytes = 0.0, 0, 0.0, 0
    n_lines = 0
    n_align_files = 0
    boundaries_dump = []

    for entry in gt:
        data = (files_dir / entry["file"]).read_bytes()
        assert len(data) == entry["n_bytes"], entry["file"]
        bounds, lengths, ce, ntg, inf = run_file(model, data, seq)
        chunk_lengths.extend(lengths)
        ce_sum += ce
        n_targets += ntg
        infer_s += inf
        total_bytes += len(data)
        n_lines += data.count(b"\n") + 1
        boundaries_dump.append({"file": entry["file"],
                                "n_bytes": len(data),
                                "boundary_positions": bounds})
        if not is_hnet:
            continue
        # alignment: drop forced window-start cuts from both sides
        forced = {p for p in range(seq, len(data), seq)}
        candidates = set(range(1, len(data))) - forced
        pred = (set(bounds) & candidates)
        if not entry["parse_ok"]:
            continue
        n_align_files += 1
        gold_lexer = set(entry["lexer_boundaries"]) & candidates
        gold_ast = set(entry["ast_boundaries"]) & candidates
        # sets must be globally unique per file; offset them by file
        off = entry["offset"]
        pred_all |= {p + off for p in pred}
        gold_lexer_all |= {p + off for p in gold_lexer}
        gold_ast_all |= {p + off for p in gold_ast}
        lexer_hits = set(entry["lexer_boundaries"])
        for p in pred:
            cat = classify_preceding(data, p, lang)
            rec = breakdown.setdefault(
                cat, {"n_boundaries": 0, "n_lexer_aligned": 0})
            rec["n_boundaries"] += 1
            if p in lexer_hits:
                rec["n_lexer_aligned"] += 1

    result = {
        "run_name": run_name,
        "checkpoint": str(ckpt_path),
        "lang": lang,
        "model_type": ckpt["model_type"],
        "seed": ckpt.get("seed"),
        "params": ckpt.get("params"),
        "test_bytes": total_bytes,
        "n_test_files": len(gt),
        "n_files_in_alignment": n_align_files,
    }

    if is_hnet:
        n_candidates = sum(
            max(0, e["n_bytes"] - 1) - (e["n_bytes"] - 1) // seq
            for e in gt if e["parse_ok"])
        # whitespace baseline: a boundary wherever the previous byte is
        # whitespace, over the same candidate positions
        ws_pred = set()
        for entry in gt:
            if not entry["parse_ok"]:
                continue
            data = (files_dir / entry["file"]).read_bytes()
            forced = {p for p in range(seq, len(data), seq)}
            for p in range(1, len(data)):
                if p not in forced and data[p - 1] in (0x20, 0x09, 0x0A, 0x0D):
                    ws_pred.add(p + entry["offset"])
        bd_total = sum(r["n_boundaries"] for r in breakdown.values()) or 1
        for rec in breakdown.values():
            rec["share"] = round(rec["n_boundaries"] / bd_total, 4)
            rec["lexer_precision"] = round(
                rec["n_lexer_aligned"] / rec["n_boundaries"], 4) \
                if rec["n_boundaries"] else 0.0
        result["measure_1_alignment"] = {
            "lexer": prf(pred_all, gold_lexer_all),
            "ast": prf(pred_all, gold_ast_all),
            "random_baseline": {
                "lexer": random_baseline(len(pred_all), gold_lexer_all,
                                         n_candidates),
                "ast": random_baseline(len(pred_all), gold_ast_all,
                                       n_candidates),
                "note": "analytic expectations for the same number of "
                        "boundaries placed uniformly at random over the "
                        "candidate positions",
            },
            "whitespace_baseline": {
                "lexer": prf(ws_pred, gold_lexer_all),
                "ast": prf(ws_pred, gold_ast_all),
            },
            "breakdown_by_preceding": dict(
                sorted(breakdown.items(),
                       key=lambda kv: -kv[1]["n_boundaries"])),
            "n_candidate_positions": n_candidates,
        }
        lengths = np.array(chunk_lengths, dtype=np.float64)
        result["measure_2_chunk_lengths"] = {
            "n_chunks": int(len(lengths)),
            "mean": round(float(lengths.mean()), 4),
            "median": round(float(np.median(lengths)), 4),
            "p90": round(float(np.percentile(lengths, 90)), 4),
            "max": int(lengths.max()),
            "chunks_per_line": round(len(lengths) / max(n_lines, 1), 4),
            "histogram": length_hist(chunk_lengths),
        }
        bpe_info = None
        tok_path = ROOT / "results" / "bpe" / f"{lang}.json"
        if tok_path.exists():
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import bpe_baseline
            test_blob = b"".join(
                (files_dir / e["file"]).read_bytes() for e in gt)
            n_tokens = bpe_baseline.count_tokens(tok_path, test_blob)
            bpe_info = {
                "tokenizer": str(tok_path),
                "bytes_per_token": round(len(test_blob) / n_tokens, 4),
                "n_tokens_on_test": n_tokens,
                "bits_per_byte": None,
                "bits_per_byte_note": "not applicable: the BPE baseline "
                                      "has no language model of its own; "
                                      "the next-byte comparison uses the "
                                      "byte baseline runs",
            }
        result["measure_3_compression"] = {
            "bytes_per_chunk": round(total_bytes / max(len(chunk_lengths), 1), 4),
            "sequence_reduction_factor": round(
                total_bytes / max(len(chunk_lengths), 1), 4),
            "note": "for a byte stream segmented into chunks, bytes per "
                    "chunk and the sequence reduction factor are the "
                    "same number",
            "bpe": bpe_info,
        }

    log = ckpt.get("log") or []
    result["measure_4_efficiency"] = {
        "inference_bytes_per_s": round(total_bytes / infer_s, 1)
        if infer_s > 0 else None,
        "inference_wall_s": round(infer_s, 2),
        "training_bytes_per_s": log[-1]["bytes_per_s"] if log else None,
        "training_note": "training throughput is the final logged value "
                         "from the checkpoint's train log",
    }
    result["measure_5_next_byte"] = {
        "bits_per_byte": round(ce_sum / max(n_targets, 1) / math.log(2), 4),
        "n_target_bytes": n_targets,
    }

    out_dir = out_dir or (ROOT / "results" / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{run_name}.json").write_text(json.dumps(result, indent=1))
    if is_hnet:
        (out_dir / f"{run_name}.boundaries.json").write_text(json.dumps(
            {"run_name": run_name, "lang": lang, "files": boundaries_dump},
            indent=1))
        first = gt[0]
        data = (files_dir / first["file"]).read_bytes()
        fb = next(b["boundary_positions"] for b in boundaries_dump
                  if b["file"] == first["file"])
        chunks, prev = [], 0
        for bnd in fb + [len(data)]:
            chunks.append(data[prev:bnd].decode("utf-8", errors="replace"))
            prev = bnd
        (out_dir / f"{run_name}.overlay.txt").write_text("|".join(chunks))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run directory under results/, "
                                  "e.g. results/smoke_python_hnet")
    ap.add_argument("--checkpoint", help="path to checkpoint.pt")
    ap.add_argument("--max-files", type=int, default=0,
                    help="limit test files (debugging only)")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
        run_name = ckpt_path.parent.name
    elif args.run:
        run_dir = Path(args.run)
        if not run_dir.is_absolute():
            run_dir = ROOT / run_dir
        ckpt_path = run_dir / "checkpoint.pt"
        run_name = run_dir.name
    else:
        ap.error("one of --run or --checkpoint is required")
    if not ckpt_path.exists():
        print(f"checkpoint not found: {ckpt_path}")
        return 1
    result = evaluate_run(run_name, ckpt_path, args.max_files,
                          Path(args.out_dir) if args.out_dir else None)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
