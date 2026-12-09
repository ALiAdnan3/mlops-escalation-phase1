| model | split | precision | recall | f1 | pr_auc | recall_R1 | recall_R2 | recall_R3 |
|---|---|---|---|---|---|---|---|---|
| baseline-bm25 | val | 0.337 | 0.632 | 0.440 | 0.501 | 0.687 | 0.575 | 0.633 |
| baseline-bm25 | test | 0.349 | 0.690 | 0.463 | 0.554 | 0.820 | 0.548 | 0.697 |
| v1 tfidf+logreg | val | 0.955 | 0.980 | 0.968 | 0.994 | 0.993 | 0.967 | 0.980 |
| v1 tfidf+logreg | test | 0.978 | 0.984 | 0.981 | 0.996 | 0.983 | 0.977 | 0.989 |
| champion v2-bge-small-retr-logreg-C1-kb200 | val | 0.769 | 0.890 | 0.825 | 0.884 | 0.967 | 0.973 | 0.784 |
| champion v2-bge-small-retr-logreg-C1-kb200 | test | 0.741 | 0.882 | 0.805 | 0.841 | 0.967 | 0.973 | 0.764 |
