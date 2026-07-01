# Quant Trading

Professional quantitative trading research and execution scaffold.

This repository is initialized for production-grade quantitative research, risk
management, backtesting, and future execution workflows. No trading strategy is
implemented yet.

## Design Principles

- Correctness before profitability.
- Statistical validity before optimization.
- Explicit risk controls before live execution.
- Reproducible research without look-ahead bias, survivorship bias, or leakage.
- Modular Python code with tests for business logic.

## Project Structure

```text
.
├── config/                 # Non-secret configuration examples
├── data/                   # Local data artifacts, ignored except .gitkeep files
│   ├── features/
│   ├── models/
│   ├── processed/
│   └── raw/
├── docs/                   # Architecture and research documentation
├── notebooks/              # Exploratory notebooks only, no business logic
├── src/
│   └── quant_trading/
│       ├── analytics/      # Metrics, reports, trade logs, equity curves
│       ├── broker/         # Broker adapters and account interfaces
│       ├── execution/      # Execution orchestration and order routing
│       ├── indicators/     # Technical and statistical indicators
│       ├── optimization/   # Walk-forward, sensitivity, and robustness tooling
│       ├── risk/           # Position sizing, drawdown protection, kill switches
│       ├── strategy/       # Strategy interfaces and future implementations
│       ├── utils/          # Shared helpers
│       └── visualization/  # Charts and dashboards
├── tests/                  # Unit and integration tests
├── main.py                 # Repository-level CLI entrypoint
├── pyproject.toml          # Packaging and tool configuration
└── requirements.txt        # Development install target
```

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Quality Checks

```bash
ruff check .
black --check .
pytest
mypy src tests
```

## Historical Data Download

Binance OHLCV downloads are handled through a CCXT-backed adapter and saved as
Parquet:

```python
from datetime import UTC, datetime

from quant_trading.broker import BinanceHistoricalDataDownloader, OhlcvDownloadConfig

config = OhlcvDownloadConfig(
    symbol="BTC/USDT",
    timeframe="1h",
    since=datetime(2024, 1, 1, tzinfo=UTC),
)

downloader = BinanceHistoricalDataDownloader()
result = downloader.download(config)
downloader.close()
print(result.output_path)
```

Downloaded datasets are validated before they are persisted. Invalid datasets
raise a structured `DataValidationError` containing a `ValidationReport`; the
validator does not repair, fill, deduplicate, sort, or otherwise mutate market
data.

## Data Validation

OHLCV validation lives in `quant_trading.data.validation` and returns structured
reports covering duplicate timestamps, missing candles, chronological order,
UTC timestamps, OHLC relationships, negative volume, missing values, infinite
values, empty datasets, timeframe consistency, data types, duplicate rows,
future timestamps, gap statistics, and coverage.

## Research Guardrails

Every future strategy must define entries, exits, stop loss, take profit, trailing
stop, position sizing, risk per trade, max drawdown, daily loss limit, session
filter, trend filter, volume filter, volatility filter, slippage, and commission.

Profitability claims require net profit, CAGR, Sharpe, Sortino, Calmar, profit
factor, win rate, max drawdown, an equity curve, a trade log, walk-forward
analysis, out-of-sample testing, parameter sensitivity, and Monte Carlo
simulation.

## Data Policy

The `data/` directory is intended for local artifacts. Raw market data, processed
features, model binaries, and generated reports are ignored by Git by default.
