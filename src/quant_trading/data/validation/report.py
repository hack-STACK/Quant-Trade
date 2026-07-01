"""Structured validation report objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class ValidationStatus(StrEnum):
    """Dataset-level validation status."""

    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"


class ValidationSeverity(StrEnum):
    """Severity level for one validation issue."""

    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """One structured validation issue emitted by a validation rule."""

    rule_name: str
    severity: ValidationSeverity
    message: str
    count: int = 0


@dataclass(frozen=True, slots=True)
class GapStatistics:
    """Summary statistics for timestamp gaps."""

    expected_interval_seconds: float | None
    observed_gap_count: int
    largest_gap_seconds: float | None
    missing_candle_count: int


@dataclass(frozen=True, slots=True)
class DatasetCoverage:
    """Dataset time coverage summary."""

    first_timestamp: datetime | None
    last_timestamp: datetime | None
    expected_rows: int | None
    observed_rows: int
    coverage_ratio: float | None


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Structured validation report for one OHLCV dataset."""

    dataset_name: str
    exchange: str
    symbol: str
    timeframe: str
    total_rows: int
    first_timestamp: datetime | None
    last_timestamp: datetime | None
    duplicate_count: int
    missing_candle_count: int
    invalid_ohlc_count: int
    invalid_volume_count: int
    nan_count: int
    infinity_count: int
    validation_status: ValidationStatus
    warnings: tuple[str, ...] = field(default_factory=tuple)
    errors: tuple[str, ...] = field(default_factory=tuple)
    duplicate_row_count: int = 0
    future_timestamp_count: int = 0
    invalid_type_count: int = 0
    invalid_timeframe_count: int = 0
    unordered_timestamp_count: int = 0
    non_utc_timestamp_count: int = 0
    gap_statistics: GapStatistics | None = None
    coverage: DatasetCoverage | None = None
    issues: tuple[ValidationIssue, ...] = field(default_factory=tuple)

    @property
    def is_valid(self) -> bool:
        """Return whether the dataset passed validation without errors."""
        return self.validation_status in {ValidationStatus.PASSED, ValidationStatus.WARNING}
