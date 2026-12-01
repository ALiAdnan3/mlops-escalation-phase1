# Agent evals (live)

| metric | value |
| --- | --- |
| mode | live |
| model | gpt-6-luna |
| cases | 21 |
| route_accuracy | 1.0 |
| tool_selection | 1.0 |
| must_contain | 0.857 |
| groundedness | 1.0 |
| judge_grounded | 1.0 |
| latency_p50_s | 3.164 |
| latency_max_s | 3.827 |
| tokens_total | 27934 |
| gate | PASS |

| case | route ok | tools | ok | contains | grounded | latency s |
| --- | --- | --- | --- | --- | --- | --- |
| refund-how | True | search_kb | True | True | 0.895 | 3.364 |
| refund-policy | True | search_kb | True | True | 0.632 | 3.827 |
| order-status | True | lookup_order | True | False | 0.6 | 2.894 |
| order-track | True | lookup_order | True | True | 0.6 | 2.778 |
| payment-methods | True | search_kb | True | False | 1.0 | 2.886 |
| shipping-address | True | search_kb | True | True | 0.778 | 3.626 |
| cancel-order | True | search_kb | True | True | 0.8 | 3.342 |
| delivery-time | True | search_kb | True | True | 0.923 | 3.345 |
| create-account | True | search_kb | True | True | 0.667 | 3.389 |
| password | True | search_kb | True | True | 0.842 | 3.421 |
| invoice | True | search_kb | True | True | 0.909 | 3.359 |
| change-order | True | search_kb | True | True | 0.923 | 3.804 |
| cancel-fee | True | search_kb | True | True | 0.917 | 3.209 |
| chat-speak | True | search_kb | True | True | 0.778 | 3.164 |
| human | True | create_ticket |  |  |  | 0.051 |
| complaint | True | create_ticket |  |  |  | 0.066 |
| payment-issue | True | create_ticket |  |  |  | 0.055 |
| delete-account | True | create_ticket |  |  |  | 0.057 |
| switch-account | True | create_ticket |  |  |  | 0.152 |
| review | True | create_ticket |  |  |  | 0.057 |
| newsletter | True | create_ticket |  |  |  | 0.053 |
