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
| latency_p50_s | 0.062 |
| latency_max_s | 0.074 |
| tokens_total | 0 |
| gate | PASS |

| case | route ok | tools | ok | contains | grounded | latency s |
| --- | --- | --- | --- | --- | --- | --- |
| refund-how | True | search_kb | True | True | 1.0 | 0.064 |
| refund-policy | True | search_kb | True | True | 0.985 | 0.065 |
| order-status | True | lookup_order | True | True | 1.0 | 0.057 |
| order-track | True | lookup_order | True | True | 1.0 | 0.036 |
| payment-methods | True | search_kb | True | True | 1.0 | 0.057 |
| shipping-address | True | search_kb | True | True | 1.0 | 0.062 |
| cancel-order | True | search_kb | True | True | 1.0 | 0.065 |
| delivery-time | True | search_kb | True | True | 0.983 | 0.06 |
| create-account | True | search_kb | True | True | 1.0 | 0.068 |
| password | True | search_kb | True | True | 1.0 | 0.065 |
| invoice | True | search_kb | True | True | 1.0 | 0.063 |
| change-order | True | search_kb | True | True | 1.0 | 0.062 |
| cancel-fee | True | search_kb | True | True | 1.0 | 0.063 |
| chat-speak | True | search_kb | True | True | 1.0 | 0.07 |
| human | True | create_ticket |  |  |  | 0.074 |
| complaint | True | create_ticket |  |  |  | 0.039 |
| payment-issue | True | create_ticket |  |  |  | 0.033 |
| delete-account | True | create_ticket |  |  |  | 0.033 |
| switch-account | True | create_ticket |  |  |  | 0.038 |
| review | True | create_ticket |  |  |  | 0.036 |
| newsletter | True | create_ticket |  |  |  | 0.036 |
