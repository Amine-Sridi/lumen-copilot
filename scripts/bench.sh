#!/usr/bin/env bash
# Run the LLM benchmark on the 20 test questions and print CV-ready numbers.
#
#   cp .env.example .env   # then put your GROQ_API_KEY (and optional Langfuse keys) in .env
#   ./scripts/bench.sh
#
# Override the models with MODELS="a,b,c" and the judge with JUDGE="x".
# Ollama example on your own GPU: MODELS="groq/openai/gpt-oss-20b,ollama/qwen2.5:3b"
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi
: "${GROQ_API_KEY:?Set GROQ_API_KEY in .env (cp .env.example .env) or export it; free key at https://console.groq.com/keys}"
MODELS="${MODELS:-groq/openai/gpt-oss-20b,groq/openai/gpt-oss-120b}"
JUDGE="${JUDGE:-groq/openai/gpt-oss-120b}"
SLEEP="${SLEEP:-0}"  # rate limits are handled by waiting in lumen/llm.py

[ -f lumen.db ] || ./scripts/download_data.sh
python -m eval.run_eval --split test --models "$MODELS" --variants pipeline,baseline --judge-model "$JUDGE" --sleep "$SLEEP"
LATEST="$(ls -d results/eval_runs/*/ | sort | tail -1)"
python -m eval.kappa export --run "$LATEST" --n 40
python scripts/cv_numbers.py
echo
echo "Next: label eval/annotations.csv (human_acceptable = 1 or 0), then run: python -m eval.kappa score"
