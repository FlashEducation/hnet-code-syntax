#!/usr/bin/env python3
"""BPE tokenizer baseline (plan phase 4, completing the phase 1-2 stub).

Trains a byte-level BPE per language on that language's train split
(vocab size from configs/base.json, 4096) and saves the merge table to
results/bpe/<lang>.json. Its role in the evaluation is the compression
comparison in plan measure 3: bytes per token on the test split versus
the H-Net bytes per chunk, computed through count_tokens(), which
src/evaluate.py calls when a tokenizer file exists.

There is deliberately NO BPE language model here. Bits per byte for the
BPE baseline is therefore not applicable; the plan's next-byte
comparison (measure 5) is carried by the byte baseline model already
in the training grid, and evaluate.py records that note in its output
wherever it reports BPE numbers.

Implementation: classic word-frequency BPE. The corpus is pretokenized
into whitespace runs, word runs, and punctuation runs (regex below);
merges are learned within pretokens only, weighted by pretoken counts,
with a pair-to-pretoken index and a lazy heap so training on the 3 MB
train split takes minutes, not hours. Encoding applies the learned
merges in rank order, memoized per unique pretoken.

Usage:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python src/bpe_baseline.py \
      --lang python
"""
import argparse
import heapq
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRETOKEN = re.compile(rb"\s+|\w+|[^\w\s]+")
BASE_VOCAB = 256


def pretokenize(data: bytes):
    return PRETOKEN.findall(data)


def train_bpe(data: bytes, vocab_size: int = 4096, log_every: int = 500):
    """Learn merges on raw bytes. Returns (merges, stats) where merges
    is a list of [a, b] token-id pairs in rank order; token ids below
    256 are single bytes, merge i creates token id 256 + i."""
    counts = Counter(pretokenize(data))
    words = {tuple(w): c for w, c in counts.items()}  # tuple of byte ids
    pair_counts = Counter()
    pair_to_words = {}
    for w, c in words.items():
        for pair in zip(w, w[1:]):
            pair_counts[pair] += c
            pair_to_words.setdefault(pair, set()).add(w)
    heap = [(-c, pair) for pair, c in pair_counts.items()]
    heapq.heapify(heap)

    merges = []
    n_merges = vocab_size - BASE_VOCAB
    t0 = time.time()
    while len(merges) < n_merges and heap:
        neg_c, pair = heapq.heappop(heap)
        if pair_counts.get(pair, 0) != -neg_c or pair_counts.get(pair, 0) == 0:
            continue  # stale heap entry
        new_id = BASE_VOCAB + len(merges)
        merges.append([pair[0], pair[1]])
        affected = list(pair_to_words.get(pair, ()))
        for w in affected:
            c = words.pop(w, None)
            if c is None:
                continue
            # strip this word's old pair contributions
            for old_pair in zip(w, w[1:]):
                pair_counts[old_pair] -= c
                if pair_counts[old_pair] <= 0:
                    del pair_counts[old_pair]
                s = pair_to_words.get(old_pair)
                if s is not None:
                    s.discard(w)
            # merge every occurrence of pair in w
            new_w = []
            i = 0
            while i < len(w):
                if i < len(w) - 1 and w[i] == pair[0] and w[i + 1] == pair[1]:
                    new_w.append(new_id)
                    i += 2
                else:
                    new_w.append(w[i])
                    i += 1
            new_w = tuple(new_w)
            words[new_w] = words.get(new_w, 0) + c
            for new_pair in zip(new_w, new_w[1:]):
                pair_counts[new_pair] = pair_counts.get(new_pair, 0) + c
                pair_to_words.setdefault(new_pair, set()).add(new_w)
                heapq.heappush(heap, (-pair_counts[new_pair], new_pair))
        if len(merges) % log_every == 0:
            print(f"merge {len(merges)}/{n_merges} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    stats = {"n_merges": len(merges),
             "vocab_size": BASE_VOCAB + len(merges),
             "n_unique_pretokens": len(counts),
             "train_seconds": round(time.time() - t0, 1)}
    return merges, stats


def _encode_pretoken(ids, ranks, memo):
    key = ids
    if key in memo:
        return memo[key]
    ids = list(ids)
    while len(ids) > 1:
        best_rank, best_i = None, -1
        for i in range(len(ids) - 1):
            r = ranks.get((ids[i], ids[i + 1]))
            if r is not None and (best_rank is None or r < best_rank):
                best_rank, best_i = r, i
        if best_i < 0:
            break
        new_id = BASE_VOCAB + best_rank
        merged = []
        i = 0
        pair = (ids[best_i], ids[best_i + 1])
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        ids = merged
    out = tuple(ids)
    memo[key] = out
    return out


def count_tokens(tokenizer_path, data: bytes) -> int:
    """Total BPE tokens for a byte string under a saved tokenizer."""
    tok = json.loads(Path(tokenizer_path).read_text())
    ranks = {(a, b): i for i, (a, b) in enumerate(tok["merges"])}
    memo = {}
    total = 0
    for pretoken, c in Counter(pretokenize(data)).items():
        encoded = _encode_pretoken(tuple(pretoken), ranks, memo)
        total += len(encoded) * c
    return total


def tokenizer_path_for(lang: str) -> Path:
    return ROOT / "results" / "bpe" / f"{lang}.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--vocab-size", type=int, default=0,
                    help="default: configs/base.json bpe_baseline")
    args = ap.parse_args()
    cfg = json.loads((ROOT / "configs" / "base.json").read_text())
    vocab = args.vocab_size or cfg["bpe_baseline"]["vocab_size"]
    train = (ROOT / "data" / "splits" / args.lang / "train.bin").read_bytes()
    test = (ROOT / "data" / "splits" / args.lang / "test.bin").read_bytes()
    print(f"training BPE lang={args.lang} vocab={vocab} "
          f"train_bytes={len(train)}", flush=True)
    merges, stats = train_bpe(train, vocab)
    out = tokenizer_path_for(args.lang)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"lang": args.lang, "merges": merges, **stats}, indent=1))
    n_test_tokens = count_tokens(out, test)
    n_train_tokens = count_tokens(out, train)
    print(f"saved {out} merges={stats['n_merges']} "
          f"train_seconds={stats['train_seconds']}")
    print(f"bytes/token train={len(train) / n_train_tokens:.4f} "
          f"test={len(test) / n_test_tokens:.4f}")
    print("note: BPE bits per byte is not applicable (no BPE language "
          "model); see module docstring.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
