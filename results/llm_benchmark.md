# LLM benchmark

Split: test (20 questions). Generated 2026-12-06 23:53 UTC by eval/run_eval.py. Judge: groq/openai/gpt-oss-120b (not applied to its own answers).

| Model | Variant | Numbers correct | Right tool | Valid JSON 1st try | Abstained | Judge acceptable | Median latency (s) | Cost / 1000 q (USD) | Provider errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| groq/openai/gpt-oss-120b | pipeline | 100% | 100% | 100% | 0% | - | 0.86 | 0.0 | 0 |
| groq/openai/gpt-oss-120b | baseline | 65% | - | - | 0% | - | 0.72 | 0.0 | 0 |
| groq/openai/gpt-oss-20b | pipeline | 100% | 100% | 100% | 0% | 100% | 0.69 | 0.0 | 0 |
| groq/openai/gpt-oss-20b | baseline | 55% | - | - | 0% | 58% | 0.69 | 0.0 | 0 |

## Failures by type

- groq/openai/gpt-oss-120b / pipeline: none
- groq/openai/gpt-oss-120b / baseline: {'missing_product': 4, 'wrong_or_missing_number': 3}
- groq/openai/gpt-oss-20b / pipeline: none
- groq/openai/gpt-oss-20b / baseline: {'missing_product': 6, 'wrong_or_missing_number': 3}
