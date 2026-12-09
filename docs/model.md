# Model, registry and drift (owner: C)

How the production model is served, checked, monitored, retrained and replaced. Shapes and exit codes are in
[contracts.md](contracts.md); numbers below come from `reports/` and `benchmarks/production.json`.

## The production model

`escalation-model` v5, run `v2-bge-small-retr+emb-hgb-leaf15-kb200`: query embedding (bge-small) plus
retrieval features against a 4800-entry KB, classified by gradient boosting, threshold 0.357.

| Test split | F1 | Precision | Recall | PR-AUC | Recall R2 |
| --- | --- | --- | --- | --- | --- |
| BM25 baseline | 0.463 | 0.349 | 0.690 | 0.554 | 0.548 |
| TF-IDF + logistic regression | 0.981 | 0.978 | 0.984 | 0.996 | 0.977 |
| Champion (v5) | 0.982 | 0.979 | 0.986 | 0.998 | 0.980 |

Labels are a rule on the Bitext intent, so a text-only model already scores very high. The retrieval model is
barely better on F1; its practical gain is that every decision comes with the KB answers behind it.

The **head** (`escalation_model.joblib`) bundles the classifier, threshold, KB embeddings and KB texts. It is
all the service needs besides the query encoder.

## Serving encoder (ONNX, int8)

The service encodes queries with ONNX Runtime, without torch. `scripts/export_onnx.py --int8` exports the
pinned bge-small revision and quantises the weights to int8 (126.8 MB → 32.2 MB). The file is tracked by DVC.

`scripts/check_parity.py` runs in CI and compares this path with the training path:

| Check | Required | Measured |
| --- | --- | --- |
| Embedding cosine, all 4035 val queries (minimum) | ≥ 0.999 | 0.99944 |
| Same escalate decision on val | ≥ 99.5% | 99.78% |
| Test F1 through ONNX | benchmark − 0.005 | 0.9815 (benchmark 0.9824) |
| Test recall R2 through ONNX | benchmark − 0.01 | 0.9799 (0.9799) |
| Test PR-AUC through ONNX | benchmark − 0.005 | 0.9976 (0.9977) |

**Probability differences are reported, not gated.** An earlier check required every probability to differ by
at most 0.02. The int8 encoder cannot meet it: about 3% of queries move by more than 0.02, the largest by
0.26, because gradient-boosted trees jump when a feature crosses a split. Decisions and test quality hold, so
those are what is gated. The cost is that the displayed probability can differ from the training path.

## Evaluation gate (CI)

`src/gate.py` scores a candidate head on the fixed clean test split and fails if F1, recall R2 or PR-AUC is
below `benchmarks/production.json` minus its tolerance. It refuses to compare (exit 2) if the data or the
cached embeddings are not the benchmarked ones. The draft PR from `demo/degraded-head` shows a weak model
(test F1 0.805) being blocked.

## Registry and champion

| Thing | Meaning |
| --- | --- |
| alias `champion`, stage Production | the model that should be serving |
| alias `challenger`, stage Staging | retrained, waiting for the promotion decision |
| tag `rejected` | failed promotion, superseded, or the drill model; rollback never restores it |
| tag `rolled_back` | removed from production by a rollback |
| Redis key `champion` | what the service actually serves |

The service re-reads the Redis key at most every 5 s (`HEAD_REFRESH_S`) and downloads the new head when the
version changes, so promotion and rollback need no redeploy. If the key is absent it uses the registry alias.
If a download fails it keeps serving the previous head.

## Drift detection

Each request adds a row to a Redis window of the last 200: query length in words and characters, top-1 KB
similarity, the gap to the second match, probability and decision. `GET /drift` compares the window with
`serving/assets/reference.json` (val queries through the serving path).

Alert: at least 2 features with PSI > 0.2, **or** the escalation rate moved by more than 10 points; never with
fewer than 50 rows. KS p-values are shown for information.

Measured offline on 300 random windows of 200 test queries: clean traffic alerted in 0.3% or less, the
`mixed`, `typos` and `verbose` scenarios in 100%. `shout` (upper case) has almost no effect.

The reference is not rebuilt on promotion. After changing the champion or the encoder, run
`python scripts/build_reference.py` and commit the file.

## Retraining and promotion

```bash
python -m src.retrain --batch data/drift/feedback_train.parquet --out reports/retrain.json
python -m src.promote --out reports/promotion.json        # --dry-run: verdict only
```

**Feedback data is simulated.** `dvc repro simulate_drift` applies the `mixed` text transforms of
`scripts/simulate_traffic.py` to val (split into two halves by near-duplicate group) and to test. Labels are
unchanged, because they follow the intent. Rows sent to `POST /feedback` are stored but not used for training.

`retrain` refits the champion's recipe on train + one drifted half of val, tunes the threshold on the other
half, and registers the result as `challenger`. It refuses batches containing train or test rows.

`promote` compares challenger and champion and needs all three:

| Check | Rule | Champion | Challenger |
| --- | --- | --- | --- |
| Clean test F1 | at most 0.005 lower | 0.9824 | 0.9862 |
| Clean test recall R2 | at most 0.01 lower | 0.9799 | 0.9799 |
| Drifted test F1 | at least 0.01 higher | 0.8945 | 0.9289 |

These challenger numbers are from an offline run on 2026-12-09 with a local registry.

On a pass, registry and Redis move to the challenger and the old champion is archived. On a fail, production
is untouched and the challenger is tagged `rejected`. Retraining twice on the same batch gives no further
gain, so the second challenger is rejected.

## Rollback drill

`src/weak_model.py` registers the champion's recipe trained on shuffled labels (val F1 0.256). It is registered
as **v6**, with no alias. Running `retrain.yml` with `drill_bad_version=6` forces it into production; the
canary must fail and `src.rollback` restores the previous champion.

Canary on the serving code with the int8 encoder, offline:

| Model | Agreement (≥ 0.85) | Escalation recall (≥ 0.80) |
| --- | --- | --- |
| Champion | 0.99 | 1.00 |
| Retrained challenger | 0.99 | 1.00 |
| Weak model | 0.59 | 0.27 |

## Limitations

- Drifted test recall on R2 (payment issues, account deletion) falls from 0.940 to 0.926 with the retrained
  model. The promotion rule does not check it.
- The drifted test set uses the same transforms as the feedback data, so the gain is optimistic compared with
  drift of an unseen kind.
- `benchmarks/production.json` describes v5 and is not updated by a promotion.
- No API rate limit is implemented. The LLM path has its own caps.
