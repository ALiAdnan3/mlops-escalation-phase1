# Prompt gate

The reply prompt (`prompts/reply_v1.txt`) is a versioned artifact, gated like the model. A prompt change
that makes the LLM invent an order number, drop the ETA or stop handing escalations to a human must not
reach production, so `src/prompt_gate.py` runs the real reply path on 30 fixed cases and fails the PR if
any of them breaks a rule.

```bash
set -a && . ./.env && set +a                      # OPENAI_API_KEY, LLM_MODEL, LLM_REASONING_EFFORT
python -m src.prompt_gate --out reports/prompt_gate.json
python -m src.prompt_gate build                    # rebuild prompts/gate_set_v1.json (needs data/ via dvc pull)
```

Exit codes: `0` passed, `1` failed, `2` error (no key, API unreachable, quota). The last log line is the
one-line verdict shown in the CI report.

## When it runs

| Where | When |
| --- | --- |
| `ci.yml` job `prompt-gate` | PRs that change `prompts/`, `serving/reply.py` or `src/prompt_gate.py` |
| `prompt-gate.yml` | weekly (Monday 06:00 UTC) and on demand, to catch the hosted model changing under the same name |

It never blocks the model gate: the template path works without any LLM.

## The case set (`prompts/gate_set_v1.json`)

Built once from the clean test split (seed 7) and committed, so every run scores the same inputs.

| Cases | What they cover |
| --- | --- |
| 8 escalated | one per escalation intent plus a second complaint: the reply must hand over, not solve |
| 10 tool cases | every mock-tool outcome: order shipped / delivered / processing / no order number given, cancel confirmed / refused, refund requested / rejected / approved / paid |
| 12 other intents | KB-answer only, one per remaining intent |

Bitext queries contain `{{Order Number}}`-style placeholders; a real customer types a value, so the order
number becomes the case's order and other placeholders get neutral wording (`customer_text`). Each case is
assembled exactly as the service assembles it (`serving.tools.run_tool`, `reply.template_reply`,
`reply.llm_input`) and sent with the service's own `OpenAIResponder` (same model, token cap and reasoning
effort; only the timeout is longer, 30 s with 2 retries, because the gate judges the prompt, not the network).

## Checks

Hard checks, any failure fails the gate:

- non-empty reply, no `{{...}}` left, at most 130 words (the prompt asks for 120);
- **no invented facts**: every order/tracking number, ISO date, amount, email, URL or phone number in the
  reply must appear in what the model was given;
- **tool facts kept**: the ETA (shipped/processing) and refund amount (requested/approved/paid) appear,
  as ISO or written out (`December 9`, `9th of December`);
- **escalations hand over**: the reply mentions the team/agent/ticket.

Quality, on the 22 non-escalated cases: cosine similarity (`text-embedding-3-small`) between the reply and
the Bitext reference answer must average at least **0.55**, and no case may fall below **0.30**. The
template draft's similarity is reported next to it as a baseline.

The report also records latency p50/p95 and how many replies took longer than the service timeout
(`LLM_TIMEOUT_S`, 4 s). These are informational: in production a slow reply falls back to the template.

## Calibration (2026-12-08, `reply_v1`, `gpt-6-luna`)

| Run | Hard failures | Mean sim. (template) | Min sim. | Latency p50 / p95 / max | Over 4 s |
| --- | --- | --- | --- | --- | --- |
| reasoning effort default | 1 (c16 empty) | 0.603 (0.646) | 0.37 | 2.7 / 3.8 / 7.3 s | 1 |
| `LLM_REASONING_EFFORT=none` | 0 | 0.591 (0.639) | 0.38 | 1.9 / 2.1 / 2.9 s | 0 |
| `LLM_REASONING_EFFORT=low` | 0 | 0.585 (0.639) | 0.38 | 1.9 / 2.4 / 4.0 s | 1 |

What this showed:

- **Reasoning models need `LLM_REASONING_EFFORT=none`.** gpt-6-luna (like gpt-5-nano) spends output
  tokens on hidden reasoning first: 170–210 of the 300-token cap on c16 in repeat runs, and in the first
  run nothing was left for the answer. In production that silently becomes a template fallback (`fallback_reason=empty`). With
  `none` it used 0 reasoning tokens, every reply was complete, and p95 latency dropped from 3.8 s to 2.1 s.
  The setting is sent only when set, because non-reasoning models such as gpt-4o-mini reject it.
- **The LLM scores slightly below the template on similarity, by design.** The Bitext references are
  generic ("you can track your order in your account"); the template quotes the KB answer almost verbatim,
  while the LLM shortens it and leads with the concrete tool facts (carrier, ETA, amount). The lowest cases
  are tool cases (c09, c10, c17). So the threshold is set below the observed range, about 0.035
  under the lowest mean, to catch a prompt that wanders off-topic, not to reward copying the KB.
- Run-to-run noise on the mean is about ±0.01.

Re-calibrate (run 3 times, update this table and the constants in `src/prompt_gate.py`) when changing the
model, the embedding model or the case set. Changing the prompt must not need re-calibration; that is the
point of the gate.

## Changing the prompt

1. Copy `prompts/reply_v1.txt` to `prompts/reply_v2.txt` and point `serving/reply.py` `PROMPT_PATH` at it,
   so the old version stays reproducible.
2. Run the gate locally, then open a PR; the `prompt-gate` job runs it again and the verdict appears in the
   CI report comment. The full per-case report (reply, draft, reference, errors, similarity) is in the
   `ci-out-prompt-gate` artifact.

Cost: 30 short Responses calls plus one embeddings call, under $0.01 a run.
