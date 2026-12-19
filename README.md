# H-Net Chunk Boundaries Across Python, JavaScript, C#, and Java

**Paper (PDF):** [Do Learned Chunks Learn Syntax? H-Net Chunk Boundaries Across Four Programming Languages](hnet-code-syntax-paper.pdf)

Proof of concept for the plan in `plan.md`: train a small H-Net style
byte-level model per programming language and measure whether its learned
chunk boundaries align with each language's syntax. Paper target: arXiv
only (decided 2026-12-12).

## Status

Phases 1 and 2 of the plan are built: data pipeline, syntax ground truth,
the H-Net model, the no-chunking byte baseline, the shared training
harness, and a Python smoke run. The full training grid (24 runs, 3000
steps each) was launched on 2026-12-12 and runs in the background via
run_grid.sh (see "Full runs" below). Phase 4, the evaluation harness,
is also built: src/evaluate.py (the five measures), src/transfer.py
(the 4 by 4 router transfer matrix), and the finished BPE tokenizer
baseline in src/bpe_baseline.py. Evaluation was validated end to end
on the smoke checkpoint; headline numbers are in results/SUMMARY.md.

## Layout

```
plan.md                  the approved research plan
configs/base.json        the single config: model, baseline, BPE scaffold,
                         training, per-language data paths
src/fetch_corpora.py     shallow-clone the source repos into data/raw
src/build_splits.py      dedup, normalize, and cut the byte splits
src/ground_truth.py      lexer + AST boundary extraction for test splits
src/model.py             HNet and ByteBaseline
src/train.py             shared training harness + boundary dump
src/bpe_baseline.py      byte-level BPE tokenizer trainer (phase 4)
src/evaluate.py          the five measures for one checkpoint (phase 4)
src/transfer.py          4 by 4 cross-language router transfer (phase 4)
data/raw/<lang>/<repo>   cloned sources (not committed anywhere, local only)
data/splits/<lang>/      train.bin, val.bin, test.bin, test_files/,
                         test_manifest.json; data/splits/manifest.json
data/ground_truth/       <lang>.json boundary files for the evaluator
results/                 run outputs: checkpoint.pt, train_log.json,
                         boundaries.json, overlay.txt
results/eval/            per-run eval JSON + boundary dumps + overlays,
                         transfer_matrix.json; results/SUMMARY.md is the
                         cross-language results table scaffold
results/bpe/             trained BPE tokenizers, <lang>.json
.venv/                   project virtual environment
```

## Environment

All runs execute on a dedicated Linux VM at nice priority with limited
threads.

- Python 3.12.3, venv at `.venv/`
- torch 2.15.0+cpu (CPU-only wheel index), numpy 2.5.5
- tree-sitter 0.27.0 with tree-sitter-javascript 0.25.0,
  tree-sitter-c-sharp 0.24.0, tree-sitter-java 0.23.5
- VM: 4 vCPUs visible (about 1.5 shared cores effective), about 8 GB RAM,
  248 GB free disk at setup time

Rebuild the environment:

```
cd ~/workspace/hnet-poc
python3 -m venv .venv
mkdir -p .tmp   # pip needs a TMPDIR bigger than the 512 MB /tmp tmpfs
TMPDIR=$PWD/.tmp .venv/bin/pip install --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/cpu
TMPDIR=$PWD/.tmp .venv/bin/pip install --no-cache-dir numpy tree-sitter \
    tree-sitter-javascript tree-sitter-c-sharp tree-sitter-java
```

Note: the first install attempt failed with "No space left on device"
because pip unpacked into the small /tmp tmpfs. Setting TMPDIR to a
folder on the main disk fixes it. That was the only install incident;
torch CPU itself installed cleanly.

## Data

Sources (all permissively licensed; full list with licenses in
`data/splits/manifest.json`):

- Python: pallets/flask, pallets/click, pallets/werkzeug, pallets/jinja
  (BSD-3), psf/requests (Apache-2.0), python-attrs/attrs (MIT)
- JavaScript: expressjs/express, axios/axios, moment/moment,
  preactjs/preact (all MIT)
- C#: JamesNK/Newtonsoft.Json (MIT), serilog/serilog (Apache-2.0)
- Java: google/gson, FasterXML/jackson-core (both Apache-2.0)

Pipeline: `python3 src/fetch_corpora.py` then `python3 src/build_splits.py`.
Controls: exact-content dedup by sha256 before splitting, CRLF normalized
to LF, UTF-8 only, comments kept, per-file cap 200 KB, minified files
excluded (name contains `.min.` or any line over 2000 chars), vendored
and build directories excluded, deterministic seeded file order.

### Scale adjustments versus the plan (and why)

The plan proposed 100 MB train per language and 30 to 50M parameters,
sized for a GPU. My binding decision was that compute must be
reasonable and must not slow my computer down, and all training runs on
this CPU-only VM. Adjusted scale, recorded here per the plan's honesty
rules:

- Train split: 3,000,000 bytes per language (val 150,000, test 250,000),
  identical budgets for all four languages, so the fairness controls in
  plan section 4 still hold exactly.
- Model: about 5.5M parameters (H-Net), sequence length 512, batch 16,
  2 torch threads, nice priority.
- Seeds: the harness takes --seed; the full runs use seeds 0, 1, 2 as
  planned, just at the smaller scale.

Resulting split sizes (bytes): every language hit the budgets within a
few dozen bytes. Python 2,999,989 train / 149,987 val / 249,988 test;
JavaScript 2,999,982 / 149,997 / 249,993; C# 2,999,984 / 149,972 /
249,965; Java 2,999,899 / 149,956 / 249,986.

## Syntax ground truth

`python src/ground_truth.py` writes `data/ground_truth/<lang>.json`: per
test file, lexer token boundary offsets and AST node boundary offsets
(cut positions p, 0 < p < n_bytes), the parser used, and a parse_ok flag.

- Python: stdlib `tokenize` for lexer boundaries, stdlib `ast` for AST
  boundaries. 40 test files, 0 parse failures.
- JavaScript: tree-sitter-javascript (leaf nodes as tokens). 56 files,
  1 parse failure (recorded, excluded from AST scoring by the evaluator).
- C#: tree-sitter-c-sharp. 64 files, 1 parse failure.
- Java: tree-sitter-java. 34 files, 0 parse failures.

A hand lexer fallback exists in the same script (--lexer-only, or
automatic if tree-sitter is missing); it was not needed.

## Model

`src/model.py`, following the plan at reduced scale:

- Byte embedding (256) + learned positions, 2-layer byte encoder.
- Routing module: boundary score from cosine similarity of projected
  adjacent encoder states, the H-Net score s_t = 0.5 (1 - cos(q_t,
  k_{t-1})), detrended by a per-position EMA of the score and passed
  through a learnable scale and bias to give p_t.
- Selection: top-k per sequence by p_t, k = seq_len / target_ratio,
  first byte always a boundary. This is a deliberate deviation from
  H-Net's p > 0.5 threshold: seven probe runs (documented in
  src/model.py comments) showed the threshold rule collapses at this
  scale, because the raw score distribution is near-constant across
  positions early in training (the whole population flips across 0.5
  together), and plain top-k without detrending degenerates to the
  first k positions (adjacent causal encoder states get systematically
  more similar with position). Top-k plus EMA detrending was the first
  configuration with a verified healthy eval distribution. With top-k
  the rate is exact by construction, and the scientific question (where
  the router ranks boundaries, versus syntax) is unaffected.
- Chunk pooling by mean, 4-layer transformer main network over chunks,
  dechunking by gathering each byte position's own chunk state,
  2 causal decoder blocks, tied output head.
- Auxiliary loss in the H-Net ratio / load balancing style: with
  F = mean boundary probability and target ratio N = 4, the loss is
  (N (F - 1/N))^2 + (1 - G) + U, where G is the mean p over selected
  positions and U the mean p over unselected ones (a ranking margin),
  weighted 0.1. The router also receives LM gradient through a
  straight-through scale on chunk representations.
- Parameter counts: H-Net 5,200,386; byte baseline 4,017,920 (7 layers,
  same width, no chunking). Same harness, same optimizer (AdamW,
  lr 3e-4, cosine with 50 warmup steps), same seq len and batch.

Known simplifications to revisit before the full runs (recorded for the
paper's limitations): (1) chunk pooling is a mean over the whole chunk,
which lets a chunk state carry bytes from later in the same chunk;
H-Net instead uses the boundary position's state with causal smoothing,
and switching to that is the first fix queued for the training phase.
(2) At 120 steps the first quarter of each window received fewer
boundaries than the rest; by the 300 step smoke run the positional
histogram was close to uniform, so this may be a transient of early
training, to be rechecked at full scale. (3) One stage only; H-Net
stacks two. (4) Median chunk length is 1 byte (52% of chunks) despite
the mean of 4.0; the length distribution is heavy tailed.

## Smoke run

```
OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python src/train.py \
    --model hnet --lang python --seed 0 --steps 300 \
    --out results/smoke_python_hnet
```

Passed on 2026-12-12 (one rerun needed after a VM runtime restart
killed the first attempt at about step 50; the rerun is deterministic
and reproduced the same trajectory). Results, Python, seed 0:

- LM loss 5.49 at step 0 to 2.90 at step 299 (total loss 5.73 to 3.08);
  wall clock 1,051 s, about 2,340 bytes/s at batch 16 x 512, 2 threads.
- Boundary rate 0.250 at every logged step (exact by top-k
  construction), mean chunk length 4.00 bytes on train batches and on
  the dumped test snippet.
- Boundary placement on held out test windows (8 random windows,
  checkpoint diagnostic): counts per 64-byte position bin were
  106, 155, 157, 163, 110, 99, 110, 124 (uniform would be 128 each),
  so placement is content driven, not positional. Chunk length
  distribution: median 1, p90 11, max 38; 52% of chunks are 1 byte,
  a heavy left tail to watch in the full runs.
- The overlay (results/smoke_python_hnet/overlay.txt) shows
  morpheme-like segmentation emerging, for example
  "impor|t |py|tes|t|", "from a|t|t|r im|por|t| fields|",
  "def t|es|t|_split|s|(|self):".
- One calibration note: p_mean drifts up to about 0.48 late in training
  and the aux loss rises to about 1.87, because the ratio term tracks
  the mean of p while selection is by rank. Selection is unaffected;
  flagged for the training phase if calibrated probabilities are ever
  needed (for example for H-Net style EMA smoothing).

## Evaluation (plan phase 4)

Train the BPE tokenizers first (fast, about 25 s per language; needed
for the compression comparison inside evaluate.py):

```
for lang in python javascript csharp java; do
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python src/bpe_baseline.py \
      --lang $lang
done
```

The BPE baseline is a tokenizer only: it contributes bytes per token
to measure 3. It has no language model, so BPE bits per byte is not
applicable; the next-byte comparison (measure 5) is carried by the
byte baseline runs in the grid, and every eval JSON that reports BPE
numbers carries that note.

Evaluate one checkpoint (about 2 minutes per run at 1 thread):

```
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python src/evaluate.py \
    --run results/hnet_python_s0
# or evaluate every finished H-Net and byte run:
for d in results/hnet_* results/byte_*; do
  [ -f "$d/checkpoint.pt" ] && \
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python src/evaluate.py --run "$d"
done
```

Each run writes results/eval/<run_name>.json with all five measures,
plus <run_name>.boundaries.json and <run_name>.overlay.txt for the
figures. Definitions follow plan section 5 exactly, with two recorded
choices: the random baseline is analytic (expected precision, recall,
and F1 for the same number of boundaries placed uniformly at random
over the candidate positions), and window-start cut positions are
excluded from alignment scoring on both sides, because the router is
forced to place a boundary at every 512-byte window start by
construction. Files whose parse failed are excluded from alignment
(and counted in the JSON) but included in bits per byte and chunk
statistics. The boundary-type breakdown classifies what precedes each
predicted boundary from the raw bytes with per-language keyword sets,
because the ground truth files carry offsets only, no token types.

Cross-language transfer (plan section 6), once the four H-Net seed-0
checkpoints exist:

```
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python src/transfer.py
```

Writes results/eval/transfer_matrix.json. If any of the four
checkpoints is missing, the script lists exactly which ones and exits
without running.

Validation on the smoke checkpoint (Python, 300 steps, 2026-12-12):
lexer F1 0.2261 versus 0.1848 for the random baseline, AST F1 0.2332
versus 0.1576, bits per byte 4.2177, mean chunk length exactly 4.0,
BPE 2.8725 bytes per token versus H-Net 4.0 bytes per chunk,
inference 2,359 bytes/s. Weak, as expected at 300 steps; the point
was that the pipeline produces every measure with sane values.

## Full runs

One command per run; languages differ only by --lang and --seed.

```
for lang in python javascript csharp java; do
  for seed in 0 1 2; do
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python src/train.py \
      --model hnet --lang $lang --seed $seed --steps 3000 \
      --out results/hnet_${lang}_s${seed}
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python src/train.py \
      --model byte --lang $lang --seed $seed --steps 3000 \
      --out results/byte_${lang}_s${seed}
  done
done
```

The harness also writes a resume checkpoint (resume.pt in the run's
output directory) every 100 steps. If a run is interrupted, rerunning
the same command restores the model, optimizer, and RNG state from
that checkpoint and continues from the saved step instead of starting
over.

At the measured smoke-run speed (about 3.5 s/step, about 2,350
bytes/s at batch 16 x 512 on 2 threads) 3000 steps is roughly 3 hours
per run on this VM, so the full grid (4 languages x 3 seeds x 2 models)
is a multi-day background job at nice priority; step count can be cut
to 1500 if wall clock matters more than convergence. Evaluation (plan
phase 4) consumes the checkpoints and the boundary dumps; it does not
retrain.
