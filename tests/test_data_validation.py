from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from quant_trading.data.validation import (
    OhlcvDataValidator,
    ValidationContext,
    ValidationStatus,
)
from quant_trading.data.validation.rules import DuplicateTimestampsRule, RuleContext


def context(timeframe: str = "1m") -> ValidationContext:
    return ValidationContext(
        dataset_name="BTC_USDT_1m.parquet",
        exchange="binance",
        symbol="BTC/USDT",
        timeframe=timeframe,
        current_time=datetime(2026, 1, 1, tzinfo=UTC),
    )


def rule_context(timeframe: str = "1m") -> RuleContext:
    return context(timeframe=timeframe).to_rule_context()


def valid_frame(rows: int = 3, timeframe: str = "1min") -> pd.DataFrame:
    timestamps = pd.date_range(
        start=datetime(2024, 1, 1, tzinfo=UTC),
        periods=rows,
        freq=timeframe,
    )
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": [100.0 + value for value in range(rows)],
            "high": [101.0 + value for value in range(rows)],
            "low": [99.0 + value for value in range(rows)],
            "close": [100.5 + value for value in range(rows)],
            "volume": [10.0 + value for value in range(rows)],
            "symbol": ["BTC/USDT"] * rows,
            "timeframe": ["1m"] * rows,
            "exchange": ["binance"] * rows,
        }
    )


def test_valid_dataset_passes_validation() -> None:
    validator = OhlcvDataValidator()

    report = validator.validate(valid_frame(), context())

    assert report.validation_status == ValidationStatus.PASSED
    assert report.errors == ()
    assert report.total_rows == 3
    assert report.first_timestamp == datetime(2024, 1, 1, tzinfo=UTC)
    assert report.last_timestamp == datetime(2024, 1, 1, 0, 2, tzinfo=UTC)
    assert report.coverage is not None
    assert report.coverage.expected_rows == 3
    assert report.coverage.coverage_ratio == 1.0
    assert report.gap_statistics is not None
    assert report.gap_statistics.missing_candle_count == 0


def test_duplicate_timestamps_are_reported() -> None:
    data = valid_frame()
    data.loc[1, "timestamp"] = data.loc[0, "timestamp"]

    report = OhlcvDataValidator().validate(data, context())

    assert report.validation_status == ValidationStatus.FAILED
    assert report.duplicate_count == 2
    assert "duplicate timestamps detected" in report.errors


def test_duplicate_timestamp_rule_is_independently_testable() -> None:
    data = valid_frame()
    data.loc[1, "timestamp"] = data.loc[0, "timestamp"]

    result = DuplicateTimestampsRule().validate(data, rule_context())

    assert result.duplicate_count == 2
    assert result.issues[0].message == "duplicate timestamps detected"


def test_missing_candles_are_reported_with_gap_statistics() -> None:
    data = valid_frame(rows=4)
    data = data.drop(index=2).reset_index(drop=True)

    report = OhlcvDataValidator().validate(data, context())

    assert report.validation_status == ValidationStatus.FAILED
    assert report.missing_candle_count == 1
    assert report.gap_statistics is not None
    assert report.gap_statistics.observed_gap_count == 1
    assert report.gap_statistics.largest_gap_seconds == 120.0
    assert report.coverage is not None
    assert report.coverage.expected_rows == 4
    assert report.coverage.observed_rows == 3


def test_invalid_ohlc_relationships_are_reported() -> None:
    data = valid_frame()
    data.loc[1, "high"] = 90.0

    report = OhlcvDataValidator().validate(data, context())

    assert report.validation_status == ValidationStatus.FAILED
    assert report.invalid_ohlc_count == 1
    assert "invalid OHLC price relationships detected" in report.errors


def test_nan_values_are_reported() -> None:
    data = valid_frame()
    data.loc[1, "close"] = np.nan

    report = OhlcvDataValidator().validate(data, context())

    assert report.validation_status == ValidationStatus.FAILED
    assert report.nan_count == 1
    assert "missing values detected" in report.errors


def test_negative_volume_is_reported() -> None:
    data = valid_frame()
    data.loc[1, "volume"] = -1.0

    report = OhlcvDataValidator().validate(data, context())

    assert report.validation_status == ValidationStatus.FAILED
    assert report.invalid_volume_count == 1
    assert "negative volume detected" in report.errors


def test_unordered_timestamps_are_reported() -> None:
    data = valid_frame()
    data.loc[1, "timestamp"] = pd.Timestamp(datetime(2024, 1, 1, 0, 3, tzinfo=UTC))

    report = OhlcvDataValidator().validate(data, context())

    assert report.validation_status == ValidationStatus.FAILED
    assert report.unordered_timestamp_count == 1
    assert "timestamps must be in ascending chronological order" in report.errors


def test_empty_dataset_returns_structured_failed_report() -> None:
    data = valid_frame(rows=0)

    report = OhlcvDataValidator().validate(data, context())

    assert report.validation_status == ValidationStatus.FAILED
    assert report.total_rows == 0
    assert report.first_timestamp is None
    assert report.last_timestamp is None
    assert "dataset is empty" in report.errors


def test_infinite_values_are_reported() -> None:
    data = valid_frame()
    data.loc[1, "open"] = np.inf

    report = OhlcvDataValidator().validate(data, context())

    assert report.validation_status == ValidationStatus.FAILED
    assert report.infinity_count == 1
    assert "infinite values detected" in report.errors


def test_naive_timestamps_are_reported_as_non_utc() -> None:
    data = valid_frame()
    data["timestamp"] = data["timestamp"].dt.tz_localize(None)

    report = OhlcvDataValidator().validate(data, context())

    assert report.validation_status == ValidationStatus.FAILED
    assert report.non_utc_timestamp_count == 3
    assert "timestamp column must be timezone-aware UTC" in report.errors


def test_invalid_timeframe_is_reported() -> None:
    report = OhlcvDataValidator().validate(valid_frame(), context(timeframe="7m"))

    assert report.validation_status == ValidationStatus.FAILED
    assert report.invalid_timeframe_count == 1
    assert "unsupported timeframe: 7m" in report.errors


def test_invalid_data_types_are_reported() -> None:
    data = valid_frame()
    data["open"] = "bad"

    report = OhlcvDataValidator().validate(data, context())

    assert report.validation_status == ValidationStatus.FAILED
    assert report.invalid_type_count == 1
    assert "open column must be numeric" in report.errors


def test_future_timestamps_are_reported() -> None:
    data = valid_frame()
    data.loc[1, "timestamp"] = pd.Timestamp(datetime(2027, 1, 1, tzinfo=UTC))

    report = OhlcvDataValidator().validate(data, context())

    assert report.validation_status == ValidationStatus.FAILED
    assert report.future_timestamp_count == 1
    assert "future timestamps detected" in report.errors
