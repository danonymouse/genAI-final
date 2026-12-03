# Detection: test split

Clips: ko_03, ko_04, zh_03, zh_04

| detector | lang | gold | flagged | precision | recall | F1 |
|---|---|---|---|---|---|---|
| lexicon+novelty+llm | ko | 10 | 22 | 0.32 | 0.70 | 0.44 |
| lexicon+novelty+llm | zh | 14 | 20 | 0.20 | 0.29 | 0.24 |

Overlap matching; uncertain spans count as detections. Per-clip misses and false positives are in `reports/eval_test.json`.
