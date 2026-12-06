# Forecast backtest

150 products from M5 store CA_1, 365 days, 56.3% of product-days with zero sales. Rolling origin: 3 windows of 28 days, each forecast only from earlier days.

Best on 28-day totals: **tsb**, total-horizon WAPE 0.274 vs 0.341 for the 7-day naive mean.

| Method | Daily WAPE | 28-day total WAPE | Bias |
| --- | --- | --- | --- |
| tsb | 0.782 | 0.274 | -0.044 |
| moving_avg_28d | 0.785 | 0.278 | -0.060 |
| sba | 0.819 | 0.317 | -0.073 |
| croston | 0.828 | 0.317 | -0.024 |
| naive_7d | 0.792 | 0.341 | -0.075 |

Daily WAPE is high for every method because single days of intermittent sales are mostly noise;
the copilot uses the rate over the horizon, so the 28-day total WAPE is the decision metric.

## By demand class (Syntetos-Boylan)

Products per class: erratic 2, intermittent 112, lumpy 18, smooth 18

| Class | Method | 28-day total WAPE |
| --- | --- | --- |
| erratic | croston | 0.294 |
| erratic | sba | 0.295 |
| erratic | tsb | 0.316 |
| erratic | moving_avg_28d | 0.319 |
| erratic | naive_7d | 0.331 |
| intermittent | tsb | 0.299 |
| intermittent | moving_avg_28d | 0.310 |
| intermittent | croston | 0.354 |
| intermittent | sba | 0.357 |
| intermittent | naive_7d | 0.369 |
| lumpy | tsb | 0.262 |
| lumpy | moving_avg_28d | 0.287 |
| lumpy | sba | 0.351 |
| lumpy | naive_7d | 0.351 |
| lumpy | croston | 0.354 |
| smooth | moving_avg_28d | 0.197 |
| smooth | sba | 0.215 |
| smooth | croston | 0.220 |
| smooth | tsb | 0.223 |
| smooth | naive_7d | 0.278 |
