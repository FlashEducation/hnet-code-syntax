# Evaluation summary: H-Net chunk boundaries across four programming languages

All numbers are computed from the per-run evaluation JSON files in this
directory (`hnet_<lang>_s<seed>.json`, `byte_<lang>_s<seed>.json`, and
`transfer_matrix_seed<seed>.json`), produced by `src/evaluate.py` and
`src/transfer.py`. Headline values are the mean across seeds 0, 1, 2,
reported as mean ± sample standard deviation across the three seeds.
No run was excluded. The grid is 24 of 24 runs complete (GRID_DONE).

Models: H-Net-style byte-level model, 5,200,386 parameters, one dynamic
chunking stage, top-k boundary selection at a fixed rate of one boundary
per 4 bytes. Byte baseline: no-chunking byte-level Transformer, 4,017,920
parameters. Both trained 3000 steps on 3,000,000 train bytes per language.
Bits per byte for the H-Net model is optimistic: chunk representations
are whole-chunk means, so prediction inside a chunk conditions on later
bytes of the same chunk (see the paper draft, limitations).

## Test sets and ground truth

| Language | Test bytes | Test files | Files in alignment scoring | Parse failures | Lexer gold density | AST gold density |
| --- | --- | --- | --- | --- | --- | --- |
| Python | 249,949 | 40 | 40 | 0 | 0.1471 ± 0.0000 | 0.1153 ± 0.0000 |
| JavaScript | 249,938 | 56 | 55 | 1 | 0.2354 ± 0.0000 | 0.2426 ± 0.0000 |
| C# | 249,902 | 64 | 63 | 1 | 0.1214 ± 0.0000 | 0.1397 ± 0.0000 |
| Java | 249,953 | 34 | 34 | 0 | 0.1310 ± 0.0000 | 0.1467 ± 0.0000 |

Gold density is gold boundaries over candidate positions. It equals the
random baseline's expected precision, which is why raw F1 is not directly
comparable across languages and lift over random is reported alongside.

## Measure 1: boundary alignment with syntax (H-Net, mean ± std over seeds)

| Language | Lexer P | Lexer R | Lexer F1 | Random lexer F1 | Whitespace lexer F1 | AST P | AST R | AST F1 | Random AST F1 | Whitespace AST F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Python | 0.2710 ± 0.0754 | 0.4578 ± 0.1273 | 0.3405 ± 0.0947 | 0.1848 ± 0.0000 | 0.0689 ± 0.0000 | 0.1787 ± 0.0264 | 0.3850 ± 0.0570 | 0.2441 ± 0.0361 | 0.1576 ± 0.0000 | 0.2073 ± 0.0000 |
| JavaScript | 0.2950 ± 0.1073 | 0.3114 ± 0.1132 | 0.3030 ± 0.1102 | 0.2418 ± 0.0000 | 0.0018 ± 0.0000 | 0.2591 ± 0.0240 | 0.2653 ± 0.0246 | 0.2622 ± 0.0243 | 0.2455 ± 0.0000 | 0.2148 ± 0.0000 |
| C# | 0.2477 ± 0.0274 | 0.5071 ± 0.0561 | 0.3329 ± 0.0368 | 0.1631 ± 0.0000 | 0.0004 ± 0.0000 | 0.2647 ± 0.0247 | 0.4706 ± 0.0439 | 0.3388 ± 0.0316 | 0.1788 ± 0.0000 | 0.2099 ± 0.0000 |
| Java | 0.2144 ± 0.0186 | 0.4068 ± 0.0351 | 0.2808 ± 0.0243 | 0.1716 ± 0.0000 | 0.0016 ± 0.0000 | 0.2185 ± 0.0086 | 0.3701 ± 0.0145 | 0.2748 ± 0.0107 | 0.1845 ± 0.0000 | 0.2121 ± 0.0000 |

Lexer F1 lift over the random baseline (mean F1 minus mean random F1):

- Python: lexer lift +0.1557, AST lift +0.0865
- JavaScript: lexer lift +0.0612, AST lift +0.0167
- C#: lexer lift +0.1698, AST lift +0.1600
- Java: lexer lift +0.1092, AST lift +0.0903

The whitespace baseline is not rate-matched (it places a boundary after
every whitespace byte), so its precision and recall trade off differently
from the router's fixed rate.

## Measure 2: chunk lengths (H-Net, mean ± std over seeds)

| Language | Mean | Median | p90 | Max | 1-byte chunk share | Chunks per line |
| --- | --- | --- | --- | --- | --- | --- |
| Python | 4.00 ± 0.00 | 1.7 ± 1.2 | 10.3 ± 1.2 | 78 ± 28 | 0.489 ± 0.151 | 7.46 ± 0.00 |
| JavaScript | 4.00 ± 0.00 | 2.0 ± 0.0 | 9.3 ± 0.6 | 81 ± 50 | 0.353 ± 0.032 | 7.42 ± 0.00 |
| C# | 4.00 ± 0.00 | 1.3 ± 0.6 | 9.7 ± 0.6 | 109 ± 23 | 0.467 ± 0.091 | 9.30 ± 0.00 |
| Java | 4.00 ± 0.00 | 1.3 ± 0.6 | 10.3 ± 0.6 | 81 ± 5 | 0.542 ± 0.064 | 8.81 ± 0.00 |

The mean is 4.0 in every language by construction: top-k selection fixes
the boundary rate at exactly one boundary per 4 bytes. The informative
statistics are the median, the 1-byte share, and the tail.

## Measure 3: compression (mean ± std over seeds)

| Language | H-Net bytes per chunk | Sequence reduction factor | BPE bytes per token (vocab 4096) |
| --- | --- | --- | --- |
| Python | 4.000 ± 0.000 | 4.000 ± 0.000 | 2.8725 ± 0.0000 |
| JavaScript | 4.000 ± 0.000 | 4.000 ± 0.000 | 2.7100 ± 0.0000 |
| C# | 4.000 ± 0.000 | 4.000 ± 0.000 | 3.4528 ± 0.0000 |
| Java | 4.000 ± 0.000 | 4.000 ± 0.000 | 3.0753 ± 0.0000 |

Bytes per chunk equals the sequence reduction factor by definition. The
BPE tokenizer has no language model, so it contributes no bits-per-byte
number; it is a compression reference only. Its bytes per token lands
below the fixed 4.0 bytes per chunk in every language.

BPE provenance: the Python value is recorded in the per-run evaluation
JSONs. The JavaScript, C#, and Java BPE tokenizers did not exist during
the main evaluation pass (those JSONs record bpe as null), so they were
trained afterwards on 2026-12-18 with src/bpe_baseline.py and scored
with evaluate.py's exact method (ground-truth test-file join plus
count_tokens). That method reproduces the recorded Python value exactly
(87,014 tokens, 2.8725 bytes per token), which validates the replication.

## Measure 4: computational efficiency (mean ± std over seeds, CPU, this VM)

| Language | H-Net inference bytes/s | Byte inference bytes/s | H-Net training bytes/s | Byte training bytes/s |
| --- | --- | --- | --- | --- |
| Python | 5186 ± 85 | 3825 ± 62 | 15260 ± 16984 | 10868 ± 5985 |
| JavaScript | 5226 ± 38 | 3660 ± 192 | 5592 ± 4092 | 6925 ± 2787 |
| C# | 5271 ± 68 | 3755 ± 4 | 14490 ± 18702 | 6465 ± 3301 |
| Java | 5245 ± 29 | 3791 ± 52 | 8187 ± 3279 | 10627 ± 3627 |

Throughput was measured on a shared CPU-only virtual machine at low
thread counts. These numbers document the cost of this study and the
relative cost of the two model types inside this setup; they are not
comparable to GPU figures in the H-Net literature. No FLOP counts were
computed, and wall clock to a fixed validation loss was not measured
(validation loss is never evaluated in this harness).

## Measure 5: next-byte prediction, bits per byte (mean ± std over seeds)

| Language | H-Net | Byte baseline | Difference (H-Net minus byte) |
| --- | --- | --- | --- |
| Python | 2.3833 ± 0.0796 | 1.5425 ± 0.0317 | +0.8409 |
| JavaScript | 2.0367 ± 0.4432 | 1.1775 ± 0.0177 | +0.8592 |
| C# | 1.8133 ± 0.0350 | 0.9788 ± 0.0141 | +0.8345 |
| Java | 2.3117 ± 0.0575 | 1.3653 ± 0.0120 | +0.9464 |

The H-Net number is not strictly causal (whole-chunk mean pooling leaks
later bytes of a chunk into predictions inside it), the H-Net model has
about 29 percent more parameters, and the two models differ in compute
per byte. The comparison is descriptive, not evidence that chunking
improves prediction.

## Boundary-type breakdown (H-Net, mean over seeds)

Share of predicted boundaries by the category of the preceding byte, and
the fraction of boundaries in that category that land exactly on a lexer
boundary (lexer precision within category). Categories are the
evaluator's, checked in the order listed in the paper draft.

### Python

| Category | Share of boundaries | Lexer precision in category |
| --- | --- | --- |
| identifier | 0.4904 ± 0.0481 | 0.1183 ± 0.0327 |
| operator | 0.1448 ± 0.0660 | 0.5926 ± 0.0247 |
| whitespace | 0.1512 ± 0.0566 | 0.0379 ± 0.0057 |
| other | 0.0774 ± 0.0288 | 0.2454 ± 0.0131 |
| bracket | 0.0820 ± 0.0110 | 0.9099 ± 0.0065 |
| indentation_change | 0.0263 ± 0.0066 | 0.4854 ± 0.1923 |
| newline | 0.0135 ± 0.0018 | 0.4217 ± 0.2057 |
| keyword | 0.0141 ± 0.0068 | 0.6400 ± 0.0607 |
| semicolon | 0.0003 ± 0.0002 | 0.0000 ± 0.0000 |

### JavaScript

| Category | Share of boundaries | Lexer precision in category |
| --- | --- | --- |
| identifier | 0.4598 ± 0.0580 | 0.1452 ± 0.0374 |
| whitespace | 0.1784 ± 0.1113 | 0.0015 ± 0.0010 |
| other | 0.1449 ± 0.0108 | 0.4538 ± 0.1070 |
| operator | 0.0877 ± 0.0382 | 0.7363 ± 0.0911 |
| bracket | 0.0737 ± 0.0154 | 0.9171 ± 0.0040 |
| indentation_change | 0.0135 ± 0.0044 | 0.0000 ± 0.0000 |
| newline | 0.0101 ± 0.0052 | 0.0000 ± 0.0000 |
| keyword | 0.0169 ± 0.0079 | 0.6857 ± 0.0658 |
| semicolon | 0.0151 ± 0.0111 | 0.9948 ± 0.0045 |

### C#

| Category | Share of boundaries | Lexer precision in category |
| --- | --- | --- |
| identifier | 0.5739 ± 0.0167 | 0.0777 ± 0.0077 |
| operator | 0.1197 ± 0.0145 | 0.6664 ± 0.0481 |
| whitespace | 0.1365 ± 0.0395 | 0.0009 ± 0.0002 |
| bracket | 0.0776 ± 0.0363 | 0.9283 ± 0.0111 |
| other | 0.0341 ± 0.0186 | 0.3714 ± 0.0497 |
| keyword | 0.0263 ± 0.0214 | 0.8456 ± 0.0442 |
| indentation_change | 0.0083 ± 0.0070 | 0.0000 ± 0.0000 |
| newline | 0.0061 ± 0.0005 | 0.0000 ± 0.0000 |
| semicolon | 0.0176 ± 0.0128 | 0.9858 ± 0.0136 |

### Java

| Category | Share of boundaries | Lexer precision in category |
| --- | --- | --- |
| identifier | 0.5155 ± 0.0390 | 0.0750 ± 0.0036 |
| operator | 0.1404 ± 0.0308 | 0.4184 ± 0.0249 |
| whitespace | 0.1159 ± 0.0076 | 0.0020 ± 0.0021 |
| bracket | 0.0649 ± 0.0042 | 0.7775 ± 0.0323 |
| indentation_change | 0.0309 ± 0.0239 | 0.0000 ± 0.0000 |
| newline | 0.0238 ± 0.0267 | 0.0000 ± 0.0000 |
| other | 0.0554 ± 0.0087 | 0.3814 ± 0.0597 |
| semicolon | 0.0387 ± 0.0002 | 0.9527 ± 0.0010 |
| keyword | 0.0145 ± 0.0003 | 0.5781 ± 0.0091 |

## Cross-language router transfer matrix (lexer F1, mean ± std over seeds 0, 1, 2)

Rows are the language the router was trained on, columns the language it
is tested on, frozen, with no adaptation. Each cell is the mean over the
three per-seed matrices.

| Train \ Test | Python | JavaScript | C# | Java |
| --- | --- | --- | --- | --- |
| Python | 0.3405 ± 0.0947 | 0.4428 ± 0.1116 | 0.3012 ± 0.0688 | 0.2769 ± 0.0515 |
| JavaScript | 0.2379 ± 0.0811 | 0.3030 ± 0.1102 | 0.2124 ± 0.0707 | 0.2092 ± 0.0642 |
| C# | 0.3760 ± 0.0462 | 0.4690 ± 0.1218 | 0.3329 ± 0.0368 | 0.2857 ± 0.0505 |
| Java | 0.3704 ± 0.0165 | 0.4684 ± 0.0412 | 0.3256 ± 0.0158 | 0.2808 ± 0.0243 |

Diagonal mean F1: 0.3143 ± 0.0694 (over the 12 diagonal seed values).
Off-diagonal mean F1: 0.3313 ± 0.1078 (over the 36 off-diagonal seed values).
Gap (diagonal minus off-diagonal): -0.0170.

Per-seed diagonal and off-diagonal means:

- Seed 0: diagonal 0.3054, off-diagonal 0.3343
- Seed 1: diagonal 0.3301, off-diagonal 0.3463
- Seed 2: diagonal 0.3073, off-diagonal 0.3133

Off-diagonal F1 values must be read against the test language's random
baseline (Measure 1 table), because gold density differs by language.
Mean chunk length is 4.0 in every transfer cell by construction, so
transfer tests where boundaries go, never how many.

Diagonal consistency check: each diagonal transfer cell should reproduce
the same seed's lexer F1 from the main evaluation exactly.

All 12 diagonal cells match the main evaluation values exactly.

## Per-seed appendix

| Run | Lexer F1 | AST F1 | Median chunk len | 1-byte share | Bits per byte | Inference bytes/s |
| --- | --- | --- | --- | --- | --- | --- |
| hnet_python_s0 | 0.3900 | 0.2590 | 1.0 | 0.575 | 2.2989 | 5111 |
| hnet_python_s1 | 0.2313 | 0.2029 | 3.0 | 0.314 | 2.4571 | 5167 |
| hnet_python_s2 | 0.4001 | 0.2704 | 1.0 | 0.578 | 2.3940 | 5278 |
| hnet_javascript_s0 | 0.2402 | 0.2478 | 2.0 | 0.326 | 2.2362 | 5235 |
| hnet_javascript_s1 | 0.4302 | 0.2902 | 2.0 | 0.344 | 1.5288 | 5184 |
| hnet_javascript_s2 | 0.2385 | 0.2486 | 2.0 | 0.388 | 2.3450 | 5258 |
| hnet_csharp_s0 | 0.3384 | 0.3454 | 1.0 | 0.531 | 1.8523 | 5238 |
| hnet_csharp_s1 | 0.3666 | 0.3666 | 1.0 | 0.507 | 1.8032 | 5227 |
| hnet_csharp_s2 | 0.2936 | 0.3044 | 2.0 | 0.362 | 1.7845 | 5349 |
| hnet_java_s0 | 0.2529 | 0.2652 | 1.0 | 0.600 | 2.3175 | 5279 |
| hnet_java_s1 | 0.2925 | 0.2864 | 1.0 | 0.553 | 2.2515 | 5230 |
| hnet_java_s2 | 0.2970 | 0.2728 | 2.0 | 0.473 | 2.3661 | 5227 |
| byte_python_s0 | n/a | n/a | n/a | n/a | 1.5752 | 3859 |
| byte_python_s1 | n/a | n/a | n/a | n/a | 1.5119 | 3753 |
| byte_python_s2 | n/a | n/a | n/a | n/a | 1.5403 | 3862 |
| byte_javascript_s0 | n/a | n/a | n/a | n/a | 1.1716 | 3443 |
| byte_javascript_s1 | n/a | n/a | n/a | n/a | 1.1635 | 3727 |
| byte_javascript_s2 | n/a | n/a | n/a | n/a | 1.1974 | 3810 |
| byte_csharp_s0 | n/a | n/a | n/a | n/a | 0.9700 | 3758 |
| byte_csharp_s1 | n/a | n/a | n/a | n/a | 0.9713 | 3757 |
| byte_csharp_s2 | n/a | n/a | n/a | n/a | 0.9951 | 3751 |
| byte_java_s0 | n/a | n/a | n/a | n/a | 1.3702 | 3822 |
| byte_java_s1 | n/a | n/a | n/a | n/a | 1.3516 | 3731 |
| byte_java_s2 | n/a | n/a | n/a | n/a | 1.3740 | 3821 |
