#!/usr/bin/env bash
# Run the LLM benchmark on the 20 test questions and the 20 hard questions, then print CV-ready numbers.
#
#   cp .env.example .env   # then put your GROQ_API_KEY (and optional Langfuse keys) in .env
#   ./scripts/bench.sh
#
# Override the models with MODELS="a,b,c" and the judge with JUDGE="x".
# Ollama example on your own GPU: MODELS="groq/openai/gpt-oss-20b,ollama/qwen2.5:3b"
# Run one set only with SETS=test or SETS=hard.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi
: "${GROQ_API_KEY:?Set GROQ_API_KEY in .env (cp .env.example .env) or export it; free key at https://console.groq.com/keys}"
MODELS="${MODELS:-groq/openai/gpt-oss-20b}"
JUDGE="${JUDGE:-groq/openai/gpt-oss-120b}"
SETS="${SETS:-real}"   # real (60 realistic questions), test (20 templated), hard (20 with codes)

[ -f lumen.db ] || ./scripts/download_data.sh
for set in $SETS; do
  case "$set" in
    real) QFILE=eval/questions_real.yaml; SPLIT=real; TAG=real ;;
    hard) QFILE=eval/questions_hard.yaml; SPLIT=hard; TAG=hard ;;
    test) QFILE=eval/questions.yaml; SPLIT=test; TAG="" ;;
    *) echo "unknown set $set"; exit 1 ;;
  esac
  # A fixed folder per set: if the daily quota stops the run, the same command resumes it.
  python -m eval.run_eval --questions "$QFILE" --split "$SPLIT" --tag "$TAG" --run-dir "results/eval_runs/$set" \
    --models "$MODELS" --variants pipeline,baseline --judge-model "$JUDGE"
done
for set in real test; do
  if [ -f "results/eval_runs/$set/summary.json" ] || ls results/eval_runs/$set/*.jsonl >/dev/null 2>&1; then
    python -m eval.kappa export --run "results/eval_runs/$set" --n 40; break
  fi
done
python scripts/cv_numbers.py
echo
echo "Next: label eval/annotations.csv (human_acceptable = 1 or 0), then run: python -m eval.kappa score"
