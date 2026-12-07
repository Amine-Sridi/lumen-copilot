# LLM benchmark

Split: test (20 questions). Generated 2026-12-07 00:15 UTC by eval/run_eval.py. Judge: groq/openai/gpt-oss-120b (not applied to its own answers).

| Model | Variant | Numbers correct | Right tool | Valid JSON 1st try | Abstained | Judge acceptable | Median latency (s) | Cost / 1000 q (USD) | Provider errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| groq/openai/gpt-oss-20b | pipeline | 100% | 100% | 100% | 0% | 100% | 0.6 | 0.0 | 0 |
| groq/openai/gpt-oss-20b | baseline | 45% | - | - | 0% | 45% | 0.7 | 0.0 | 0 |
| groq/openai/gpt-oss-120b | pipeline | 95% | 90% | 100% | 5% | - | 0.93 | 0.0 | 0 |
| groq/openai/gpt-oss-120b | baseline | 70% | - | - | 0% | - | 0.64 | 0.0 | 0 |

## Failures by type

- groq/openai/gpt-oss-20b / pipeline: none
- groq/openai/gpt-oss-20b / baseline: {'missing_product': 7, 'wrong_or_missing_number': 4}
- groq/openai/gpt-oss-120b / pipeline: {'abstained_no_tool': 1}
- groq/openai/gpt-oss-120b / baseline: {'missing_product': 5, 'wrong_or_missing_number': 1}
