# Lumen Copilot

An LLM stock assistant for small retailers. A shopkeeper asks in French — *"Quels produits risquent la rupture cette semaine ?"*, *"Combien de FOODS_3_090 dois-je commander ?"* — and gets a short answer whose every number comes from the shop's database, not from the model.

Lumen Copilot is the first slice of **Lumen**, a project idea for Tunisian neighbourhood shops that still run on paper: digitised inventory, demand forecasting, and an assistant on top. This repository builds inventory, forecasting and the copilot; logistics and the B2B marketplace remain on the roadmap.

## How it works

```mermaid
flowchart LR
    Q[Question in French] --> R[1. Route<br/>LLM picks a tool<br/>JSON validated by Pydantic]
    R --> X[2. Execute<br/>fixed SQLAlchemy queries<br/>+ demand forecast]
    X --> W[3. Write<br/>LLM answers from the<br/>tool result only]
    W --> C{4. Check<br/>every number in the<br/>answer is in the result?}
    C -- yes --> A[Answer]
    C -- no, once --> W
    C -- no, twice --> AB[Abstain]
```

- **Tools** (`lumen/tools.py`): `get_stock`, `top_sellers`, `days_of_cover`, `at_risk_products`, `reorder_suggestion`. The LLM chooses one and its arguments; it never writes SQL.
- **Product resolution** (`lumen/products.py`): the shopkeeper names products as at the counter ("la harissa", "yaout fraise", "coca", "zit zitoun", "foods 3 090"). Code finds the product from its name, a typo, an everyday word or a misspelled code. When several products fit ("le lait": demi-écrémé, entier, concentré, infantile), the copilot asks which one instead of guessing. The router can also answer "no tool" when the data cannot answer (turnover, margins, prices, deliveries).
- **Number check** (`lumen/checker.py`): extracts every number from the answer (French formats included) and rejects any that is not in the tool result or the question.
- **Baseline** (`answer_baseline`): the same LLM receives a table of all 150 products with the formulas and answers directly. The benchmark compares both.
- **LiteLLM** (`lumen/llm.py`): one function for every call, so changing model is a config string. Calls are traced in **Langfuse** when its keys are set, with the prompt name and version (`prompts/*.txt`) as metadata.
- **Evaluation** (`eval/`): three question sets. `questions_real.yaml`: 60 realistic questions written by hand (product names, typos, periods and delays in words, French category names, 7 vague products that call for a clarifying question, 8 questions the data cannot answer). `questions.yaml`: 40 templated questions with exact codes (20 dev / 20 test). `questions_hard.yaml`: 20 harder questions with codes. Expected answers are computed by the tools, never by an LLM. Metrics: answers with all expected numbers and products, right tool, valid JSON on first try, abstentions, latency, cost per 1,000 questions, failure types. An **LLM-as-a-judge** (a different model) rates each answer, and `eval/kappa.py` measures its agreement with human labels (Cohen's kappa).
- **API** (`lumen/api.py`): FastAPI with `/ask`, `/tools/{name}`, `/eval/runs` (background evaluation, results stored with SQLAlchemy).

## Data

- **Sales**: the public M5 dataset (Walmart), store CA_1, 150 products drawn with a fixed seed, last 365 days. 56.3 % of product-days have zero sales, close to the irregular demand of a small shop. Downloaded from Nixtla's mirror by `scripts/download_data.sh`; not stored in git.
- **Product names**: M5 only has codes, so each of the 150 products gets an invented French shop name (`lumen/catalog.py`), with deliberately close pairs (two milks, two tunas, two nappy sizes). Sales, stock and prices stay those of M5 (prices in USD).
- **Stock**: simulated, because M5 has none. A weekly stock check reorders up to 21 days of sales when stock falls under 7 days, with 3 days of lead time; demand above stock is lost (6.1 % of demand in the simulation). See `lumen/seed.py`.

## Results

### Demand forecast (measured)

Rolling-origin backtest, 3 windows of 28 days, each forecast only from earlier days (`python -m lumen.backtest`, full table in [results/forecast_backtest.md](results/forecast_backtest.md)).

| Method | 28-day total WAPE | Daily WAPE | Bias |
| --- | --- | --- | --- |
| **TSB** (used by the copilot) | **0.274** | 0.782 | -0.044 |
| Moving average, 28 days | 0.278 | 0.785 | -0.060 |
| SBA | 0.317 | 0.819 | -0.073 |
| Croston | 0.317 | 0.828 | -0.024 |
| Naive, last 7 days | 0.341 | 0.792 | -0.075 |

TSB's smoothing constants (0.1) were fixed before the backtest, not tuned on it. Its lead over the 28-day moving average is small overall; it is clearer on intermittent and lumpy products (130 of the 150), where it decays after runs of zero sales while Croston keeps its last estimate.

### LLM benchmark (measured, realistic split)

60 questions written by hand the way a shopkeeper talks (product names, typos, everyday words, periods and delays in words, 7 vague products that call for a clarifying question, 8 questions the data cannot answer), run with gpt-oss-20b on Groq through LiteLLM on 2026-12-07, 0 provider errors. Full table in [results/llm_benchmark_real.md](results/llm_benchmark_real.md).

| | Pipeline | Baseline (LLM reads the whole table) |
| --- | --- | --- |
| Correct answers | **54/60 (90 %)**, 95 % interval 80-95 % | 28/60 (47 %), 95 % interval 35-59 % |
| Stock, cover, reorder, explain (33) | 29/33 | 19/33 |
| Best sellers, stock-out risk (12) | 11/12 | 0/12 |
| Vague product: asks which one (7) | 6/7 | 1/7 |
| No data: says so (8) | 8/8 | 8/8 |
| Judge (gpt-oss-120b) accepts | 80 % | 48 % |

On the same questions the pipeline is right where the baseline is wrong 28 times, and the reverse happens twice (McNemar exact test, p < 0.001). The six pipeline failures, read one by one: twice the number check rejected an answer that compared stock with "a week" (7 days, a number the tool did not return) and the copilot abstained; twice the router answered "no tool" to answerable questions; once it left out the count of products at risk; once the router picked "lait entier" for "le lait" instead of asking which milk.

### LLM benchmark (measured, test split)

20 test questions never used to write the prompts (router v2, writer v1, baseline v2), run on Groq through LiteLLM on 2026-12-07, 0 provider errors. "Correct" means every expected number and product appears in the answer; full table and failure types in [results/llm_benchmark.md](results/llm_benchmark.md).

| Model | Pipeline correct | Baseline correct | Pipeline right tool | Pipeline median latency |
| --- | --- | --- | --- | --- |
| gpt-oss-20b | 100 % | 45 % | 100 % | 0.6 s |
| gpt-oss-120b | 95 % | 70 % | 90 % | 0.93 s |

- The baseline fails where it has to compute over the table: it misses products in the best-seller lists, counts 42 products at risk instead of 54 or declines to count them, and gets reorder quantities wrong.
- The single pipeline failure (gpt-oss-120b) is an over-cautious refusal: the router answered "no tool" to an "explain the reorder" question.
- LLM-as-a-judge (gpt-oss-120b, never on its own answers) accepted 100 % of the gpt-oss-20b pipeline answers and 45 % of its baseline answers. The judge is not calibrated yet: label `eval/annotations.csv` and run `python -m eval.kappa score`.
- The test questions come from templates with exact product codes, so the pipeline is close to its ceiling there. `eval/questions_hard.yaml` (misspelled codes, numbers in words, French category names, 5 questions to refuse) is the harder check: run it with `SETS=hard ./scripts/bench.sh`. The Groq free tier allows 200,000 tokens per model per day, which the runs above used up.

### What is verified

| Check | Status |
| --- | --- |
| Unit and API tests (`pytest`, 25 tests, offline with a scripted fake LLM) | passing |
| Scoring sanity check: an oracle that calls the gold tool scores 100 %, a model that answers nothing scores 0 % | passing |
| Same tool results on SQLite and PostgreSQL 16 for all 40 questions | 0 differences |
| API served by uvicorn on PostgreSQL (`/health`, `/tools`, `/eval/runs`) | working |
| Kubernetes manifests against the 1.37 schemas (`kubernetes-validate --strict`) | passing |
| LLM benchmark on the test split (2 models x pipeline/baseline) | done, results above |
| LLM benchmark on the realistic split (60 questions, gpt-oss-20b) | done, results above |
| Hard split, judge calibration, Langfuse traces, kind deployment, GitLab pipeline | to run (below) |

## Quickstart

```bash
pip install -e ".[dev]"
./scripts/download_data.sh          # M5 -> data/shop_sales.csv -> lumen.db, forecast backtest
pytest -q
cp .env.example .env                # put GROQ_API_KEY in .env (free: https://console.groq.com/keys)
uvicorn lumen.api:app --reload
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "Quels produits risquent la rupture dans les 5 prochains jours ?"}'
./scripts/bench.sh                  # benchmark on the 20 test questions
```

API keys live in `.env` (git-ignored), loaded automatically by the package and by `scripts/bench.sh`; variables exported in the shell take precedence. Optional tracing: fill `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` there.

### Judge calibration

```bash
python -m eval.kappa export --run results/eval_runs/<stamp> --n 40   # bench.sh does this
# fill eval/annotations.csv: human_acceptable = 1 or 0
python -m eval.kappa score                                           # agreement and Cohen's kappa
```

Below 0.6, fix `prompts/judge.txt` before trusting the judge.

### Docker and Kubernetes (kind)

```bash
docker compose up --build                     # PostgreSQL + seed + API on :8000

docker build -t lumen-copilot:local .
kind create cluster --name lumen
kind load docker-image lumen-copilot:local --name lumen
kubectl apply -f k8s/namespace.yaml
kubectl -n lumen create secret generic lumen-secrets \
  --from-literal=DATABASE_URL=postgresql+psycopg://lumen:lumen@postgres:5432/lumen \
  --from-literal=POSTGRES_PASSWORD=lumen --from-literal=GROQ_API_KEY=$GROQ_API_KEY \
  --from-literal=LANGFUSE_PUBLIC_KEY= --from-literal=LANGFUSE_SECRET_KEY=
kubectl apply -k k8s/
kubectl -n lumen port-forward svc/lumen-api 8000:80
```

### CI

`.gitlab-ci.yml`: lint, tests, an evaluation gate on 10 dev questions (runs only when a masked `GROQ_API_KEY` variable exists and fails under 60 % exact numbers), Kubernetes manifest validation, image build with Kaniko. `.github/workflows/ci.yml` mirrors lint, tests and manifest validation on GitHub.

## Limits

- No question comes from a real shopkeeper: the realistic set imitates how they talk, it does not replace field data.
- Product names are invented and mapped to M5 codes; a product's sales history has nothing to do with its name.
- Stock is simulated and prices are in USD (M5). The point is the method, not Tunisian figures.
- Prompts were written once and not tuned on the dev split.

## Layout

```
lumen/      data_prep, seed (stock simulation), forecast, backtest, db (SQLAlchemy), tools, llm (LiteLLM), copilot, checker, api
eval/       questions.yaml, make_questions, scoring, judge, kappa, run_eval
prompts/    router, writer, baseline, judge (versioned)
k8s/        namespace, configmap, secret example, postgres, seed job, api
results/    forecast_backtest.md/json, llm_benchmark.md/json after bench.sh
```
