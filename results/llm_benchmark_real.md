# LLM benchmark

Split: real (60 questions). Generated 2026-12-07 21:14 UTC by eval/run_eval.py. Judge: groq/openai/gpt-oss-120b (not applied to its own answers).

| Model | Variant | Numbers correct | Right tool | Valid JSON 1st try | Abstained | Judge acceptable | Median latency (s) | Cost / 1000 q (USD) | Provider errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| groq/openai/gpt-oss-20b | pipeline | 90% | 94% | 100% | 30% | 80% | 0.56 | 0.0 | 0 |
| groq/openai/gpt-oss-20b | baseline | 47% | - | - | 0% | 48% | 0.64 | 0.0 | 0 |

## Failures by type

- groq/openai/gpt-oss-20b / pipeline: {'abstained_no_tool': 2, 'abstained_unsupported_number': 2, 'answered_instead_of_asking': 1, 'wrong_or_missing_number': 1}
- groq/openai/gpt-oss-20b / baseline: {'answered_instead_of_asking': 6, 'missing_product': 9, 'wrong_or_missing_number': 17}
