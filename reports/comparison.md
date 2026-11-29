# Candidate vs baseline (test split, scored once)

| metric | baseline-bm25 | candidate | production benchmark |
| --- | ---: | ---: | ---: |
| intent_hit_at_1 | 0.7228 | 0.9030 | - |
| intent_hit_at_5 | 0.9075 | 0.9774 | - |
| mrr | 0.8045 | 0.9375 | - |
| precision | 0.3488 | 0.9782 | - |
| recall | 0.6899 | 0.9838 | - |
| f1 | 0.4633 | 0.9810 | - |
| pr_auc | 0.5537 | 0.9986 | - |
| recall_R1 | 0.8200 | 0.9967 | - |
| recall_R2 | 0.5485 | 0.9833 | - |
| recall_R3 | 0.6971 | 0.9755 | - |

**Gate: PASSED**

- ok  f1 > baseline: 0.9810 vs 0.4633
- ok  intent_hit_at_1 >= baseline: 0.9030 vs 0.7228
- ok  vs production benchmark: skipped: no benchmark file
