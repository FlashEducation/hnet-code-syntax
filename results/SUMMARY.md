# Results summary

The five measures from plan section 5, per language. H-Net rows are
means over seeds 0, 1, 2 once the grid completes; the byte baseline
and BPE columns fill in from the same evaluation pass
(src/evaluate.py, src/bpe_baseline.py, src/transfer.py).

Status: AWAITING GRID COMPLETION. The only completed evaluation is
the smoke validation row at the bottom (Python, seed 0, 300 steps),
run to prove the evaluation pipeline, not as a result.

## H-Net, by language

| Measure | Python | JavaScript | C# | Java |
|---|---|---|---|---|
| 1. Boundary F1 vs lexer (random baseline) | pending | pending | pending | pending |
| 1. Boundary F1 vs AST (random baseline) | pending | pending | pending | pending |
| 2. Mean chunk length, bytes (median, p90) | pending | pending | pending | pending |
| 3. Bytes per chunk (BPE bytes per token) | pending | pending | pending | pending |
| 4. Inference bytes/s (training bytes/s) | pending | pending | pending | pending |
| 5. Bits per byte (byte baseline bits per byte) | pending | pending | pending | pending |

## Transfer matrix (lexer F1, seed 0)

| Train \ Test | Python | JavaScript | C# | Java |
|---|---|---|---|---|
| Python | pending | pending | pending | pending |
| JavaScript | pending | pending | pending | pending |
| C# | pending | pending | pending | pending |
| Java | pending | pending | pending | pending |

## Smoke validation (Python, seed 0, 300 steps, pipeline check only)

| Measure | Value |
|---|---|
| 1. Boundary F1 vs lexer (random baseline) | 0.2261 (0.1848) |
| 1. Boundary F1 vs AST (random baseline) | 0.2332 (0.1576) |
| 2. Mean chunk length, bytes (median, p90) | 4.0 (1, 11) |
| 3. Bytes per chunk (BPE bytes per token) | 4.0 (2.8725) |
| 4. Inference bytes/s (training bytes/s) | 2,359 (2,339) |
| 5. Bits per byte | 4.2177 |
