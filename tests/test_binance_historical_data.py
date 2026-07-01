from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from quant_trading.broker.binance_historical_data import (
    BinanceHistoricalDataDownloader,
    OhlcvDownloadConfig,
    build_ohlcv_frame,
    datetime_to_milliseconds,
    retry_delay,
)
from quant_trading.data.validation import DataValidationError


class FakeExchange:
    def __init__(
        self,
        pages: list[list[list[int | float]]],
        failures_before_success: int = 0,
    ) -> None:
        """Create a fake paginated exchange."""
        self._pages = pages
        self._failures_before_success = failures_before_success
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: int | None = None,
        limit: int | None = None,
        params: dict[str, Any] | None = None,
    ) -> list[list[int | float]]:
        self.calls.append(
            {
                "symbol": symbol,
                "timeframe": timeframe,
                "since": since,
                "limit": limit,
                "params": params,
            }
        )
        if self._failures_before_success > 0:
            self._failures_before_success -= 1
            raise TimeoutError("temporary exchange failure")
        if not self._pages:
            return []
        return self._pages.pop(0)

    def close(self) -> None:
        self.closed = True


def candle(timestamp: datetime, price: float) -> list[int | float]:
    timestamp_ms = datetime_to_milliseconds(timestamp)
    return [timestamp_ms, price, price + 1.0, price - 1.0, price + 0.5, 10.0]


def test_download_saves_paginated_ohlcv_to_parquet(tmp_path: Path) -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    pages = [
        [candle(start, 100.0), candle(start + timedelta(minutes=1), 101.0)],
        [candle(start + timedelta(minutes=2), 102.0)],
    ]
    exchange = FakeExchange(pages=pages)
    downloader = BinanceHistoricalDataDownloader(exchange=exchange, sleep=lambda _: None)
    config = OhlcvDownloadConfig(
        symbol="BTC/USDT",
        timeframe="1m",
        since=start,
        until=start + timedelta(minutes=3),
        output_dir=tmp_path,
        limit=2,
    )

    result = downloader.download(config)

    assert result.rows == 3
    assert result.output_path.exists()
    saved = pd.read_parquet(result.output_path)
    assert list(saved.columns) == [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "symbol",
        "timeframe",
        "exchange",
    ]
    assert saved["symbol"].unique().tolist() == ["BTC/USDT"]
    assert saved["timeframe"].unique().tolist() == ["1m"]
    assert result.validation_report is not None
    assert result.validation_report.is_valid
    assert exchange.calls[0]["since"] == datetime_to_milliseconds(start)
    assert exchange.calls[1]["since"] == datetime_to_milliseconds(start + timedelta(minutes=1)) + 1


def test_download_retries_transient_failures(tmp_path: Path) -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    exchange = FakeExchange(
        pages=[[candle(start, 100.0)]],
        failures_before_success=2,
    )
    sleep_calls: list[float] = []
    downloader = BinanceHistoricalDataDownloader(exchange=exchange, sleep=sleep_calls.append)
    config = OhlcvDownloadConfig(
        symbol="ETH/USDT",
        timeframe="5m",
        since=start,
        output_dir=tmp_path,
        limit=100,
        max_retries=3,
        retry_delay_seconds=0.5,
    )

    result = downloader.download(config)

    assert result.rows == 1
    assert sleep_calls == [0.5, 1.0]
    assert len(exchange.calls) == 3


def test_download_raises_after_retry_exhaustion(tmp_path: Path) -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    exchange = FakeExchange(pages=[], failures_before_success=3)
    downloader = BinanceHistoricalDataDownloader(exchange=exchange, sleep=lambda _: None)
    config = OhlcvDownloadConfig(
        symbol="ETH/USDT",
        timeframe="1h",
        since=start,
        output_dir=tmp_path,
        max_retries=2,
    )

    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        downloader.download(config)


def test_build_ohlcv_frame_preserves_rows_without_repairing_data() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    duplicate = candle(start, 100.0)
    replacement = candle(start, 101.0)
    later = candle(start + timedelta(minutes=1), 102.0)

    frame = build_ohlcv_frame(
        [duplicate, replacement, later],
        symbol="BTC/USDT",
        timeframe="1m",
    )

    assert len(frame) == 3
    assert frame.loc[0, "open"] == 100.0
    assert frame.loc[1, "open"] == 101.0
    assert frame.loc[0, "exchange"] == "binance"


def test_download_raises_structured_validation_error_before_saving(tmp_path: Path) -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    exchange = FakeExchange(
        pages=[
            [
                candle(start, 100.0),
                candle(start, 101.0),
            ]
        ],
    )
    downloader = BinanceHistoricalDataDownloader(exchange=exchange, sleep=lambda _: None)
    config = OhlcvDownloadConfig(
        symbol="BTC/USDT",
        timeframe="1m",
        since=start,
        output_dir=tmp_path,
        limit=100,
    )

    with pytest.raises(DataValidationError) as exc_info:
        downloader.download(config)

    assert exc_info.value.report.duplicate_count == 2
    assert not list(tmp_path.glob("*.parquet"))


def test_config_validates_time_bounds() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)

    with pytest.raises(ValueError, match="since must be earlier"):
        OhlcvDownloadConfig(
            symbol="BTC/USDT",
            timeframe="1m",
            since=start,
            until=start,
        )


def test_retry_delay_uses_exponential_backoff() -> None:
    assert retry_delay(base_delay_seconds=0.25, attempt=1) == 0.25
    assert retry_delay(base_delay_seconds=0.25, attempt=3) == 1.0
