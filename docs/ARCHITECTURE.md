# Architecture

This project uses a `src` layout with one installable package:
`quant_trading`.

The package is organized by domain boundary rather than by framework:

- `strategy`: strategy interfaces and future strategy implementations.
- `data`: market data quality, validation reports, and dataset checks.
- `indicators`: deterministic market indicators and statistical transforms.
- `risk`: sizing, exposure limits, drawdown protection, and kill switches.
- `execution`: order lifecycle orchestration.
- `broker`: broker and exchange adapters.
- `optimization`: walk-forward analysis, sensitivity tests, and robustness tools.
- `analytics`: performance metrics, trade logs, and reporting.
- `visualization`: charts, dashboards, and exploratory visual summaries.
- `utils`: shared infrastructure that has no trading-domain ownership.

No business logic should live in notebooks. Notebooks may call package code for
research, diagnostics, and visualization.

## Data Validation Boundary

The data validation layer is responsible only for detecting dataset quality
issues and returning structured reports. It must not repair market data by
filling missing candles, sorting rows, deduplicating records, normalizing
timestamps, or coercing invalid values.

Downloaders and ingestion adapters may use validation reports to decide whether
data is safe to persist or pass downstream. Indicators, backtesting,
optimization, machine learning, and live trading components should consume only
datasets that have passed validation.
