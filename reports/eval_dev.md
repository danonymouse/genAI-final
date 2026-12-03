# Detection: dev split

Clips: ko_01, ko_02, zh_01, zh_02

| detector | lang | gold | flagged | precision | recall | F1 |
|---|---|---|---|---|---|---|
| lexicon | ko | 14 | 6 | 0.17 | 0.07 | 0.10 |
| lexicon | zh | 18 | 4 | 1.00 | 0.22 | 0.36 |
| lexicon+novelty | ko | 14 | 14 | 0.14 | 0.14 | 0.14 |
| lexicon+novelty | zh | 18 | 11 | 0.82 | 0.50 | 0.62 |
| lexicon+contrast | ko | 14 | 8 | 0.12 | 0.07 | 0.09 |
| lexicon+contrast | zh | 18 | 16 | 0.31 | 0.28 | 0.29 |
| lexicon+contrast+novelty | ko | 14 | 15 | 0.13 | 0.14 | 0.14 |
| lexicon+contrast+novelty | zh | 18 | 23 | 0.43 | 0.56 | 0.49 |
| lexicon+llm | ko | 14 | 11 | 0.36 | 0.29 | 0.32 |
| lexicon+llm | zh | 18 | 13 | 0.69 | 0.50 | 0.58 |
| lexicon+novelty+llm | ko | 14 | 19 | 0.26 | 0.36 | 0.30 |
| lexicon+novelty+llm | zh | 18 | 18 | 0.67 | 0.67 | 0.67 |

Overlap matching; uncertain spans count as detections. Per-clip misses and false positives are in `reports/eval_dev.json`.
