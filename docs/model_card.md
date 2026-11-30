# Model card: `escalation-model`

Format after Mitchell et al., "Model Cards for Model Reporting" (2019). Update it whenever a version is
promoted with different data or features. The numbers below are for registry version 1 (the DVC
pipeline's champion). Retrained versions carry their own metrics as registry tags and in their MLflow runs.

## Model details
- **What it does:** decides, for one customer-support message, whether the bot may answer it from the
  knowledge base (KB) or must hand it to a human (`escalate`). It also returns the best-matching KB answers
  and a word-level explanation.
- **Type:** gradient-boosted trees (scikit-learn `HistGradientBoostingClassifier`) on retrieval features
  plus the query embedding. The features come from a frozen sentence-embedding model
  (`BAAI/bge-small-en-v1.5`, pinned revision) and exact cosine top-k search over the KB.
- **Selection:** 16-config sweep (2 embedders × 2 top-k × [3 logistic-regression C values + 1 HGB
  setting]), chosen on
  validation F1. The decision threshold (0.184) was tuned on validation. The test set was scored once.
- **Owners:** MLOps course team (members A, B, C). Code: `src/training/`. Registry: MLflow
  `escalation-model`, alias `champion`.
- **Version and lineage:** every version is tagged with `data_version`, `testset_md5`, `git_sha` and the
  MLflow run id, and retrained versions also with the labelled `batches` they used.

## Intended use
- **In scope:** routing English support messages in the domains of the Bitext customer-support dataset
  (orders, refunds, payments, accounts, delivery). Used as a gate in front of the KB/LLM answer writer.
- **Out of scope:** legal, medical or safety-critical decisions; languages other than English; domains
  far from the 27 Bitext intents. Not for deciding anything about a customer beyond "who answers".
- **Users:** a support platform. People see its effect as a bot answer or a hand-off ticket.

## Factors
- **Writing style:** the main known factor. SMS-style text (chat-speak, typos, no vowels) lowers F1 from
  0.98 to 0.72. The closed loop retrains on labelled batches from that channel (F1 0.85 afterwards).
- **Rule groups:** recall is reported per escalation rule (R1 human/complaint, R2 high-risk,
  R3 out-of-KB) because a missed escalation costs more than an unneeded one.

## Metrics
Precision, recall and F1 at the tuned threshold, plus PR-AUC (threshold-free). Recall per rule.
Retrieval quality: intent hit@1/@5 and MRR. Same metric code for the baseline and the model
(`src/training/metrics.py`).

| test split (scored once) | BM25 baseline | champion v1 |
| --- | ---: | ---: |
| escalation F1 | 0.463 | **0.981** |
| precision / recall | 0.349 / 0.690 | 0.978 / 0.984 |
| PR-AUC | 0.554 | 0.999 |
| recall R1 / R2 / R3 | 0.820 / 0.548 / 0.697 | 0.997 / 0.983 / 0.976 |
| intent hit@1 / MRR | 0.723 / 0.805 | 0.903 / 0.938 |

## Evaluation data
Group-aware, leak-free split of Bitext (26,872 rows, 27 intents). Near-duplicate queries never cross
splits. The test set's md5 is pinned, and the CI gate only compares models scored on the same test set.
The shifted test set is the same test set put through the deterministic SMS-style transform
(`src/monitoring/simulate.py`, fixed seed).

## Training data
The Bitext train split. The KB holds the response texts of train rows only, with out-of-KB (R3) intents
removed. Labels are a frozen rule on the intent (`configs/labels.yaml`); the positive rate is 26%.

## Quantitative analyses
Confusion matrix and PR curve: `reports/figures/`. Champion vs challenger on clean and shifted test sets:
in each retrain run in MLflow (`champion_*` / `challenger_*` metrics).

## Ethical considerations
- Support messages can contain personal data. The API logs a hash of the query, not the text
  (`LOG_RAW_QUERIES=false`). LangSmith traces record only sizes.
- Over-escalation costs staff time; under-escalation leaves an upset or at-risk customer with a bot. The
  threshold favours recall on R1/R2.

## Caveats and recommendations
- The labels are only as good as Bitext's intent annotation; they are a rule, not a human judgement per
  message.
- Bitext is synthetic-looking, templated text. Expect lower scores on real traffic, which is why
  live drift monitoring and shadow scoring exist.
- Retrain and re-run the gate after changing the embedder, the KB or the label rules.
