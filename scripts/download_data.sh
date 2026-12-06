#!/usr/bin/env bash
# Download the public M5 sales data (Walmart, via Nixtla's mirror) and build the shop dataset.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
if [ ! -f data/m5.zip ]; then
  curl -L --fail -o data/m5.zip "https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip"
fi
python -m lumen.data_prep --zip data/m5.zip --out data/shop_sales.csv
python -m lumen.seed --data data/shop_sales.csv
python -m lumen.backtest --data data/shop_sales.csv --out results
