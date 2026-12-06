#!/usr/bin/env bash
# Create github.com/<you>/lumen-copilot and push this history (needs the GitHub CLI logged in: gh auth login).
set -euo pipefail
cd "$(dirname "$0")/.."
git config user.name "Amine Sridi"
git config user.email "amine.sridi@etudiant-enit.utm.tn"
gh repo create lumen-copilot --public --source . --remote origin --push \
  --description "LLM stock copilot for small retailers: tool calling over SQLAlchemy, number checks, LiteLLM model comparison, LLM-as-a-judge"
