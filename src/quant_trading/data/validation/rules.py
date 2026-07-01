"""Independently testable OHLCV validation rules."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype

from quant_trading.data.validation.report import ValidationIssue, ValidationSeverity

TIMESTAMP_COLUMN = "timestamp"
OPEN_COLUMN = "open"
HIGH_COLUMN = "high"
LOW_COLUMN = "low"
CLOSE_COLUMN = "close"
VOLUME_COLUMN = "volume"
OHLCV_COLUMNS = (
    TIMESTAMP_COLUMN,
    OPEN_COLUMN,
    HIGH_COLUMN,
    LOW_COLUMN,
    CLOSE_COLUMN,
    VOLUME_COLUMN,
)
NUMERIC_OHLCV_COLUMNS = (OPEN_COLUMN, HIGH_COLUMN, LOW_COLUMN, CLOSE_COLUMN, VOLUME_COLUMN)

TIMEFRAME_TO_SECONDS: dict[str, int] = {
    "1s": 1,
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1_800,
    "1h": 3_600,
    "2h": 7_200,
    "4h": 14_400,
    "6h": 21_600,
    "8h": 28_800,
    "12h": 43_200,
    "1d": 86_400,
    "3d": 259_200,
    "1w": 604_800,
}


@dataclass(frozen=True, slots=True)
class RuleResult:
    """Result emitted by one validation rule."""

    rule_name: str
    issues: tuple[ValidationIssue, ...] = ()
    duplicate_count: int = 0
    missing_candle_count: int = 0
    invalid_ohlc_count: int = 0
    invalid_volume_count: int = 0
    nan_count: int = 0
    infinity_count: int = 0
    duplicate_row_count: int = 0
    future_timestamp_count: int = 0
    invalid_type_count: int = 0
    invalid_timeframe_count: int = 0
    unordered_timestamp_count: int = 0
    non_utc_timestamp_count: int = 0


@dataclass(frozen=True, slots=True)
class RuleContext:
    """Context shared by all validation rules."""

    dataset_name: str
    exchange: str
    symbol: str
    timeframe: str
    current_time: datetime


class ValidationRule(Protocol):
    """Protocol implemented by all validation rules."""

    name: str

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate a dataset and return a structured rule result."""


def error(rule_name: str, message: str, count: int = 0) -> ValidationIssue:
    """Build an error issue."""
    return ValidationIssue(
        rule_name=rule_name,
        severity=ValidationSeverity.ERROR,
        message=message,
        count=count,
    )


def warning(rule_name: str, message: str, count: int = 0) -> ValidationIssue:
    """Build a warning issue."""
    return ValidationIssue(
        rule_name=rule_name,
        severity=ValidationSeverity.WARNING,
        message=message,
        count=count,
    )


def timeframe_seconds(timeframe: str) -> int | None:
    """Return timeframe duration in seconds when supported."""
    return TIMEFRAME_TO_SECONDS.get(timeframe)


def has_required_columns(data: pd.DataFrame) -> bool:
    """Return whether the DataFrame has the required OHLCV columns."""
    return set(OHLCV_COLUMNS).issubset(data.columns)


def timestamp_series(data: pd.DataFrame) -> pd.Series:
    """Return the timestamp series."""
    return data[TIMESTAMP_COLUMN]


class EmptyDatasetRule:
    """Validate that the dataset contains at least one row."""

    name = "empty_dataset"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate the dataset is not empty."""
        if data.empty:
            return RuleResult(
                rule_name=self.name,
                issues=(error(self.name, "dataset is empty"),),
            )
        return RuleResult(rule_name=self.name)


class RequiredColumnsRule:
    """Validate that required OHLCV columns exist."""

    name = "required_columns"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate required columns."""
        missing_columns = [column for column in OHLCV_COLUMNS if column not in data.columns]
        if not missing_columns:
            return RuleResult(rule_name=self.name)
        message = f"dataset is missing required columns: {', '.join(missing_columns)}"
        return RuleResult(
            rule_name=self.name,
            issues=(error(self.name, message, count=len(missing_columns)),),
            invalid_type_count=len(missing_columns),
        )


class DataTypesRule:
    """Validate timestamp and numeric OHLCV data types."""

    name = "data_types"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate OHLCV column data types."""
        if not has_required_columns(data):
            return RuleResult(rule_name=self.name)

        invalid_count = 0
        messages: list[ValidationIssue] = []
        if not is_datetime64_any_dtype(data[TIMESTAMP_COLUMN]):
            invalid_count += 1
            messages.append(error(self.name, "timestamp column must be datetime typed", count=1))

        for column in NUMERIC_OHLCV_COLUMNS:
            if not is_numeric_dtype(data[column]):
                invalid_count += 1
                messages.append(error(self.name, f"{column} column must be numeric", count=1))

        return RuleResult(
            rule_name=self.name,
            issues=tuple(messages),
            invalid_type_count=invalid_count,
        )


class TimezoneRule:
    """Validate timestamp timezone awareness and UTC normalization."""

    name = "timezone_utc"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate timestamps are timezone-aware UTC values."""
        if data.empty or TIMESTAMP_COLUMN not in data.columns:
            return RuleResult(rule_name=self.name)

        timestamps = timestamp_series(data)
        dtype_timezone = (
            getattr(timestamps.dt, "tz", None) if is_datetime64_any_dtype(timestamps) else None
        )
        if dtype_timezone == UTC:
            return RuleResult(rule_name=self.name)

        count = len(timestamps)
        return RuleResult(
            rule_name=self.name,
            issues=(error(self.name, "timestamp column must be timezone-aware UTC", count=count),),
            non_utc_timestamp_count=count,
        )


class ChronologicalOrderRule:
    """Validate ascending chronological order."""

    name = "chronological_order"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate timestamps are monotonically increasing."""
        if data.empty or TIMESTAMP_COLUMN not in data.columns:
            return RuleResult(rule_name=self.name)
        timestamps = timestamp_series(data)
        if not is_datetime64_any_dtype(timestamps):
            return RuleResult(rule_name=self.name)

        unordered_count = int((timestamps.diff().dt.total_seconds().fillna(0) < 0).sum())
        if unordered_count == 0:
            return RuleResult(rule_name=self.name)
        return RuleResult(
            rule_name=self.name,
            issues=(
                error(
                    self.name,
                    "timestamps must be in ascending chronological order",
                    unordered_count,
                ),
            ),
            unordered_timestamp_count=unordered_count,
        )


class DuplicateTimestampsRule:
    """Validate duplicate timestamps."""

    name = "duplicate_timestamps"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate that timestamp values are unique."""
        if data.empty or TIMESTAMP_COLUMN not in data.columns:
            return RuleResult(rule_name=self.name)
        duplicate_count = int(data[TIMESTAMP_COLUMN].duplicated(keep=False).sum())
        if duplicate_count == 0:
            return RuleResult(rule_name=self.name)
        return RuleResult(
            rule_name=self.name,
            issues=(error(self.name, "duplicate timestamps detected", duplicate_count),),
            duplicate_count=duplicate_count,
        )


class DuplicateRowsRule:
    """Validate full duplicate rows."""

    name = "duplicate_rows"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate that complete rows are unique."""
        if data.empty:
            return RuleResult(rule_name=self.name)
        duplicate_row_count = int(data.duplicated(keep=False).sum())
        if duplicate_row_count == 0:
            return RuleResult(rule_name=self.name)
        return RuleResult(
            rule_name=self.name,
            issues=(error(self.name, "duplicate rows detected", duplicate_row_count),),
            duplicate_row_count=duplicate_row_count,
        )


class MissingValuesRule:
    """Validate missing values."""

    name = "missing_values"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate that OHLCV columns do not contain NaN values."""
        if data.empty or not has_required_columns(data):
            return RuleResult(rule_name=self.name)
        nan_count = int(data[list(OHLCV_COLUMNS)].isna().sum().sum())
        if nan_count == 0:
            return RuleResult(rule_name=self.name)
        return RuleResult(
            rule_name=self.name,
            issues=(error(self.name, "missing values detected", nan_count),),
            nan_count=nan_count,
        )


class InfiniteValuesRule:
    """Validate infinite numeric values."""

    name = "infinite_values"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate that numeric OHLCV columns do not contain infinities."""
        if data.empty or not has_required_columns(data):
            return RuleResult(rule_name=self.name)

        infinity_count = 0
        for column in NUMERIC_OHLCV_COLUMNS:
            if is_numeric_dtype(data[column]):
                values = data[column].to_numpy(dtype=float, copy=False)
                infinity_count += int(np.isinf(values).sum())

        if infinity_count == 0:
            return RuleResult(rule_name=self.name)
        return RuleResult(
            rule_name=self.name,
            issues=(error(self.name, "infinite values detected", infinity_count),),
            infinity_count=infinity_count,
        )


class OhlcRelationshipRule:
    """Validate OHLC price relationships."""

    name = "ohlc_relationships"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate high/low/open/close relationships."""
        if data.empty or not has_required_columns(data):
            return RuleResult(rule_name=self.name)
        price_columns = (OPEN_COLUMN, HIGH_COLUMN, LOW_COLUMN, CLOSE_COLUMN)
        if any(not is_numeric_dtype(data[column]) for column in price_columns):
            return RuleResult(rule_name=self.name)

        invalid_mask = (
            (data[HIGH_COLUMN] < data[OPEN_COLUMN])
            | (data[HIGH_COLUMN] < data[CLOSE_COLUMN])
            | (data[HIGH_COLUMN] < data[LOW_COLUMN])
            | (data[LOW_COLUMN] > data[OPEN_COLUMN])
            | (data[LOW_COLUMN] > data[CLOSE_COLUMN])
        )
        invalid_count = int(invalid_mask.sum())
        if invalid_count == 0:
            return RuleResult(rule_name=self.name)
        return RuleResult(
            rule_name=self.name,
            issues=(error(self.name, "invalid OHLC price relationships detected", invalid_count),),
            invalid_ohlc_count=invalid_count,
        )


class NegativeVolumeRule:
    """Validate volume is not negative."""

    name = "negative_volume"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate non-negative volume."""
        if (
            data.empty
            or VOLUME_COLUMN not in data.columns
            or not is_numeric_dtype(data[VOLUME_COLUMN])
        ):
            return RuleResult(rule_name=self.name)
        invalid_volume_count = int((data[VOLUME_COLUMN] < 0).sum())
        if invalid_volume_count == 0:
            return RuleResult(rule_name=self.name)
        return RuleResult(
            rule_name=self.name,
            issues=(error(self.name, "negative volume detected", invalid_volume_count),),
            invalid_volume_count=invalid_volume_count,
        )


class FutureTimestampsRule:
    """Validate timestamps do not occur in the future."""

    name = "future_timestamps"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate no timestamp is later than current_time."""
        if data.empty or TIMESTAMP_COLUMN not in data.columns:
            return RuleResult(rule_name=self.name)
        timestamps = timestamp_series(data)
        if not is_datetime64_any_dtype(timestamps):
            return RuleResult(rule_name=self.name)

        current_time = context.current_time.astimezone(UTC)
        future_timestamp_count = int((timestamps > current_time).sum())
        if future_timestamp_count == 0:
            return RuleResult(rule_name=self.name)
        return RuleResult(
            rule_name=self.name,
            issues=(error(self.name, "future timestamps detected", future_timestamp_count),),
            future_timestamp_count=future_timestamp_count,
        )


class TimeframeConsistencyRule:
    """Validate that timestamp spacing matches the configured timeframe."""

    name = "timeframe_consistency"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate observed timestamp intervals against the configured timeframe."""
        expected_seconds = timeframe_seconds(context.timeframe)
        if expected_seconds is None:
            return RuleResult(
                rule_name=self.name,
                issues=(error(self.name, f"unsupported timeframe: {context.timeframe}", count=1),),
                invalid_timeframe_count=1,
            )
        if len(data) < 2 or TIMESTAMP_COLUMN not in data.columns:
            return RuleResult(rule_name=self.name)

        timestamps = timestamp_series(data)
        if not is_datetime64_any_dtype(timestamps):
            return RuleResult(rule_name=self.name)
        if not timestamps.is_monotonic_increasing:
            return RuleResult(rule_name=self.name)

        deltas = timestamps.diff().dropna().dt.total_seconds()
        invalid_interval_count = int(((deltas % expected_seconds) != 0).sum())
        if invalid_interval_count == 0:
            return RuleResult(rule_name=self.name)
        return RuleResult(
            rule_name=self.name,
            issues=(
                error(
                    self.name,
                    "timestamp intervals are inconsistent with configured timeframe",
                    invalid_interval_count,
                ),
            ),
            invalid_timeframe_count=invalid_interval_count,
        )


def calculate_missing_candles(data: pd.DataFrame, timeframe: str) -> int:
    """Calculate the number of missing candles for sorted timestamp data."""
    expected_seconds = timeframe_seconds(timeframe)
    if expected_seconds is None or len(data) < 2 or TIMESTAMP_COLUMN not in data.columns:
        return 0

    timestamps = timestamp_series(data)
    if not is_datetime64_any_dtype(timestamps) or not timestamps.is_monotonic_increasing:
        return 0

    missing = 0
    for delta_seconds in timestamps.diff().dropna().dt.total_seconds():
        if delta_seconds > expected_seconds and math.isclose(delta_seconds % expected_seconds, 0.0):
            missing += int((delta_seconds / expected_seconds) - 1)
    return missing


class MissingCandlesRule:
    """Validate that no candles are missing for the configured timeframe."""

    name = "missing_candles"

    def validate(self, data: pd.DataFrame, context: RuleContext) -> RuleResult:
        """Validate that chronological gaps do not imply missing candles."""
        missing_candle_count = calculate_missing_candles(data, context.timeframe)
        if missing_candle_count == 0:
            return RuleResult(rule_name=self.name)
        return RuleResult(
            rule_name=self.name,
            issues=(error(self.name, "missing candles detected", missing_candle_count),),
            missing_candle_count=missing_candle_count,
        )


def default_ohlcv_rules() -> tuple[ValidationRule, ...]:
    """Return the default OHLCV validation rule set."""
    return (
        EmptyDatasetRule(),
        RequiredColumnsRule(),
        DataTypesRule(),
        TimezoneRule(),
        ChronologicalOrderRule(),
        DuplicateRowsRule(),
        DuplicateTimestampsRule(),
        MissingValuesRule(),
        InfiniteValuesRule(),
        OhlcRelationshipRule(),
        NegativeVolumeRule(),
        FutureTimestampsRule(),
        TimeframeConsistencyRule(),
        MissingCandlesRule(),
    )
