"""OHLCV validation pipeline orchestration."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from quant_trading.data.validation.report import (
    DatasetCoverage,
    GapStatistics,
    ValidationIssue,
    ValidationReport,
    ValidationSeverity,
    ValidationStatus,
)
from quant_trading.data.validation.rules import (
    TIMESTAMP_COLUMN,
    RuleContext,
    RuleResult,
    ValidationRule,
    default_ohlcv_rules,
    error,
    timeframe_seconds,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ValidationContext:
    """Dataset metadata required by the OHLCV validator."""

    dataset_name: str
    exchange: str
    symbol: str
    timeframe: str
    current_time: datetime | None = None

    def to_rule_context(self) -> RuleContext:
        """Convert public validator context to rule context."""
        current_time = self.current_time or datetime.now(tz=UTC)
        if current_time.tzinfo is None:
            current_time = current_time.replace(tzinfo=UTC)
        return RuleContext(
            dataset_name=self.dataset_name,
            exchange=self.exchange,
            symbol=self.symbol,
            timeframe=self.timeframe,
            current_time=current_time.astimezone(UTC),
        )


class OhlcvDataValidator:
    """Validate OHLCV datasets and return structured reports."""

    def __init__(
        self,
        rules: tuple[ValidationRule, ...] | None = None,
        logger: logging.Logger = LOGGER,
    ) -> None:
        """Initialize the validation pipeline.

        Args:
            rules: Optional custom rule set for dependency injection.
            logger: Logger for rule-level diagnostics.
        """
        self._rules = rules or default_ohlcv_rules()
        self._logger = logger

    def validate(self, data: pd.DataFrame, context: ValidationContext) -> ValidationReport:
        """Validate an OHLCV dataset.

        Args:
            data: Dataset to validate. The validator never mutates this frame.
            context: Dataset metadata.

        Returns:
            Structured validation report.
        """
        rule_context = context.to_rule_context()
        results = [self._safe_validate_rule(rule, data, rule_context) for rule in self._rules]
        issues = tuple(issue for result in results for issue in result.issues)
        errors = tuple(
            issue.message for issue in issues if issue.severity == ValidationSeverity.ERROR
        )
        warnings = tuple(
            issue.message for issue in issues if issue.severity == ValidationSeverity.WARNING
        )
        first_timestamp, last_timestamp = timestamp_bounds(data)
        gap_statistics = build_gap_statistics(data, context.timeframe)
        coverage = build_coverage(data, context.timeframe, first_timestamp, last_timestamp)
        status = validation_status(errors=errors, warnings=warnings)

        return ValidationReport(
            dataset_name=context.dataset_name,
            exchange=context.exchange,
            symbol=context.symbol,
            timeframe=context.timeframe,
            total_rows=len(data),
            first_timestamp=first_timestamp,
            last_timestamp=last_timestamp,
            duplicate_count=sum(result.duplicate_count for result in results),
            missing_candle_count=sum(result.missing_candle_count for result in results),
            invalid_ohlc_count=sum(result.invalid_ohlc_count for result in results),
            invalid_volume_count=sum(result.invalid_volume_count for result in results),
            nan_count=sum(result.nan_count for result in results),
            infinity_count=sum(result.infinity_count for result in results),
            validation_status=status,
            warnings=warnings,
            errors=errors,
            duplicate_row_count=sum(result.duplicate_row_count for result in results),
            future_timestamp_count=sum(result.future_timestamp_count for result in results),
            invalid_type_count=sum(result.invalid_type_count for result in results),
            invalid_timeframe_count=sum(result.invalid_timeframe_count for result in results),
            unordered_timestamp_count=sum(result.unordered_timestamp_count for result in results),
            non_utc_timestamp_count=sum(result.non_utc_timestamp_count for result in results),
            gap_statistics=gap_statistics,
            coverage=coverage,
            issues=issues,
        )

    def validate_parquet(self, path: Path, context: ValidationContext) -> ValidationReport:
        """Read and validate an OHLCV Parquet dataset."""
        try:
            data = pd.read_parquet(path)
        except Exception as exc:
            issue = error("read_parquet", f"failed to read parquet dataset: {path}", count=1)
            self._logger.warning("Failed to read parquet dataset %s: %s", path, exc)
            return failed_read_report(context=context, issue=issue)
        return self.validate(data=data, context=context)

    def _safe_validate_rule(
        self,
        rule: ValidationRule,
        data: pd.DataFrame,
        context: RuleContext,
    ) -> RuleResult:
        """Run one rule without letting it crash the validation pipeline."""
        try:
            return rule.validate(data=data, context=context)
        except Exception:
            self._logger.exception("Validation rule failed: %s", rule.name)
            return RuleResult(
                rule_name=rule.name,
                issues=(error(rule.name, f"validation rule failed: {rule.name}", count=1),),
                invalid_type_count=1,
            )


def failed_read_report(context: ValidationContext, issue: ValidationIssue) -> ValidationReport:
    """Build a failed report when the dataset cannot be read."""
    return ValidationReport(
        dataset_name=context.dataset_name,
        exchange=context.exchange,
        symbol=context.symbol,
        timeframe=context.timeframe,
        total_rows=0,
        first_timestamp=None,
        last_timestamp=None,
        duplicate_count=0,
        missing_candle_count=0,
        invalid_ohlc_count=0,
        invalid_volume_count=0,
        nan_count=0,
        infinity_count=0,
        validation_status=ValidationStatus.FAILED,
        errors=(issue.message,),
        issues=(issue,),
    )


def validation_status(
    errors: tuple[str, ...],
    warnings: tuple[str, ...],
) -> ValidationStatus:
    """Calculate dataset validation status."""
    if errors:
        return ValidationStatus.FAILED
    if warnings:
        return ValidationStatus.WARNING
    return ValidationStatus.PASSED


def timestamp_bounds(data: pd.DataFrame) -> tuple[datetime | None, datetime | None]:
    """Return first and last timestamps without mutating the dataset."""
    if data.empty or TIMESTAMP_COLUMN not in data.columns:
        return None, None
    timestamps = data[TIMESTAMP_COLUMN]
    if not is_datetime64_any_dtype(timestamps):
        return None, None
    return timestamps.iloc[0].to_pydatetime(), timestamps.iloc[-1].to_pydatetime()


def build_gap_statistics(data: pd.DataFrame, timeframe: str) -> GapStatistics:
    """Build gap statistics for a dataset."""
    expected_seconds = timeframe_seconds(timeframe)
    if expected_seconds is None or len(data) < 2 or TIMESTAMP_COLUMN not in data.columns:
        return GapStatistics(
            expected_interval_seconds=float(expected_seconds) if expected_seconds else None,
            observed_gap_count=0,
            largest_gap_seconds=None,
            missing_candle_count=0,
        )

    timestamps = data[TIMESTAMP_COLUMN]
    if not is_datetime64_any_dtype(timestamps) or not timestamps.is_monotonic_increasing:
        return GapStatistics(
            expected_interval_seconds=float(expected_seconds),
            observed_gap_count=0,
            largest_gap_seconds=None,
            missing_candle_count=0,
        )

    deltas = timestamps.diff().dropna().dt.total_seconds()
    positive_gaps = deltas[deltas > expected_seconds]
    missing_candles = 0
    for delta in positive_gaps:
        if delta % expected_seconds == 0:
            missing_candles += int((delta / expected_seconds) - 1)

    largest_gap = float(positive_gaps.max()) if not positive_gaps.empty else None
    return GapStatistics(
        expected_interval_seconds=float(expected_seconds),
        observed_gap_count=len(positive_gaps),
        largest_gap_seconds=largest_gap,
        missing_candle_count=missing_candles,
    )


def build_coverage(
    data: pd.DataFrame,
    timeframe: str,
    first_timestamp: datetime | None,
    last_timestamp: datetime | None,
) -> DatasetCoverage:
    """Build dataset coverage summary."""
    expected_seconds = timeframe_seconds(timeframe)
    if (
        expected_seconds is None
        or first_timestamp is None
        or last_timestamp is None
        or last_timestamp < first_timestamp
    ):
        return DatasetCoverage(
            first_timestamp=first_timestamp,
            last_timestamp=last_timestamp,
            expected_rows=None,
            observed_rows=len(data),
            coverage_ratio=None,
        )

    span_seconds = (last_timestamp - first_timestamp).total_seconds()
    expected_rows = int(span_seconds / expected_seconds) + 1
    coverage_ratio = len(data) / expected_rows if expected_rows > 0 else None
    return DatasetCoverage(
        first_timestamp=first_timestamp,
        last_timestamp=last_timestamp,
        expected_rows=expected_rows,
        observed_rows=len(data),
        coverage_ratio=coverage_ratio,
    )
