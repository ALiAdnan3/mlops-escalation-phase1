# Agent evals (stub)

| metric | value |
| --- | --- |
| mode | stub |
| model | stub |
| cases | 21 |
| route_accuracy | 1.0 |
| tool_selection | 1.0 |
| must_contain | 1.0 |
| groundedness | 1.0 |
| judge_grounded | None |
| latency_p50_s | 0.055 |
| latency_max_s | 0.072 |
| tokens_total | 0 |
| gate | PASS |

| case | route ok | tools | ok | contains | grounded | latency s |
| --- | --- | --- | --- | --- | --- | --- |
| refund-how | True | search_kb | True | True | 1.0 | 0.072 |
| refund-policy | True | search_kb | True | True | 0.985 | 0.059 |
| order-status | True | lookup_order | True | True | 1.0 | 0.037 |
| order-track | True | lookup_order | True | True | 1.0 | 0.034 |
| payment-methods | True | search_kb | True | True | 1.0 | 0.057 |
| shipping-address | True | search_kb | True | True | 1.0 | 0.068 |
| cancel-order | True | search_kb | True | True | 1.0 | 0.058 |
| delivery-time | True | search_kb | True | True | 0.983 | 0.055 |
| create-account | True | search_kb | True | True | 1.0 | 0.053 |
| password | True | search_kb | True | True | 1.0 | 0.056 |
| invoice | True | search_kb | True | True | 1.0 | 0.058 |
| change-order | True | search_kb | True | True | 1.0 | 0.056 |
| cancel-fee | True | search_kb | True | True | 1.0 | 0.061 |
| chat-speak | True | search_kb | True | True | 1.0 | 0.058 |
| human | True | create_ticket |  |  |  | 0.031 |
| complaint | True | create_ticket |  |  |  | 0.031 |
| payment-issue | True | create_ticket |  |  |  | 0.03 |
| delete-account | True | create_ticket |  |  |  | 0.03 |
| switch-account | True | create_ticket |  |  |  | 0.031 |
| review | True | create_ticket |  |  |  | 0.03 |
| newsletter | True | create_ticket |  |  |  | 0.028 |
