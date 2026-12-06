# --- stage 1: download M5 and build the small-shop dataset (kept out of git) ---
FROM python:3.11-slim AS data
WORKDIR /app
RUN pip install --no-cache-dir "pandas>=2.1" "numpy>=1.26" && apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates && rm -rf /var/lib/apt/lists/*
COPY lumen/__init__.py lumen/data_prep.py lumen/
RUN mkdir -p data && curl -L --fail -o data/m5.zip \
      "https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip" \
    && python -m lumen.data_prep --zip data/m5.zip --out data/shop_sales.csv && rm data/m5.zip

# --- stage 2: API image ---
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY pyproject.toml README.md ./
COPY lumen lumen
COPY eval eval
COPY prompts prompts
RUN pip install --no-cache-dir .
COPY --from=data /app/data/shop_sales.csv data/shop_sales.csv
RUN useradd --create-home lumen && chown -R lumen /app
USER lumen
EXPOSE 8000
CMD ["uvicorn", "lumen.api:app", "--host", "0.0.0.0", "--port", "8000"]
