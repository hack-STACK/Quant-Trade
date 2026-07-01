"""Binance historical OHLCV downloader backed by CCXT."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

import pandas as pd

from quant_trading.data.validation import (
    DataValidationError,
    OhlcvDataValidator,
    ValidationContext,
    ValidationReport,
)

LOGGER = logging.getLogger(__name__)

OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
MILLISECONDS_PER_SECOND = 1_000
DEFAULT_OUTPUT_DIR = Path("data/raw/binance")


class CcxtOhlcvExchange(Protocol):
    """Protocol for the CCXT exchange methods used by the downloader."""

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: int | None = None,
        limit: int | None = None,
        params: dict[str, Any] | None = None,
    ) -> list[list[int | float]]:
        """Fetch OHLCV candles from an exchange."""

    def close(self) -> None:
        """Close any exchange-owned resources."""


@dataclass(frozen=True, slots=True)
class OhlcvDownloadConfig:
    """Configuration for a Binance OHLCV download job."""

    symbol: str
    timeframe: str
    since: datetime | None = None
    until: datetime | None = None
    output_dir: Path = DEFAULT_OUTPUT_DIR
    limit: int = 1_000
    max_retries: int = 3
    retry_delay_seconds: float = 1.0
    validate_data: bool = True

    def __post_init__(self) -> None:
        """Validate the download configuration."""
        if not self.symbol:
            raise ValueError("symbol must not be empty")
        if not self.timeframe:
            raise ValueError("timeframe must not be empty")
        if self.limit <= 0:
            raise ValueError("limit must be positive")
        if self.max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        if self.retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds must be non-negative")
        if self.since is not None and self.until is not None:
            since_utc = normalize_datetime(self.since)
            until_utc = normalize_datetime(self.until)
            if since_utc >= until_utc:
                raise ValueError("since must be earlier than until")


@dataclass(frozen=True, slots=True)
class DownloadResult:
    """Result metadata for a completed OHLCV download."""

    data: pd.DataFrame
    output_path: Path
    validation_report: ValidationReport | None = None

    @property
    def rows(self) -> int:
        """Return the number of downloaded candles."""
        return len(self.data)


class BinanceHistoricalDataDownloader:
    """Download Binance OHLCV history and persist it as Parquet."""

    def __init__(
        self,
        exchange: CcxtOhlcvExchange | None = None,
        validator: OhlcvDataValidator | None = None,
        sleep: Callable[[float], None] = time.sleep,
        logger: logging.Logger = LOGGER,
    ) -> None:
        """Initialize the downloader.

        Args:
            exchange: Optional exchange adapter. When omitted, a CCXT Binance
                exchange with built-in rate limiting is created lazily.
            validator: Optional OHLCV validator used before Parquet persistence.
            sleep: Sleep function used between retries.
            logger: Logger used for progress and retry messages.
        """
        self._exchange = exchange
        self._owns_exchange = exchange is None
        self._validator = validator or OhlcvDataValidator()
        self._sleep = sleep
        self._logger = logger

    def download(self, config: OhlcvDownloadConfig) -> DownloadResult:
        """Download OHLCV data according to the provided config.

        Args:
            config: Download job configuration.

        Returns:
            Data and output path metadata.
        """
        exchange = self._get_exchange()
        since_ms = datetime_to_milliseconds(config.since) if config.since is not None else None
        until_ms = datetime_to_milliseconds(config.until) if config.until is not None else None

        self._logger.info(
            "Starting Binance OHLCV download: symbol=%s timeframe=%s since=%s until=%s",
            config.symbol,
            config.timeframe,
            config.since,
            config.until,
        )

        rows = self._fetch_all_rows(
            exchange=exchange,
            config=config,
            since_ms=since_ms,
            until_ms=until_ms,
        )
        frame = build_ohlcv_frame(rows, symbol=config.symbol, timeframe=config.timeframe)
        validation_report = self._validate_frame(config=config, frame=frame)
        output_path = output_file_path(config)
        write_parquet(frame, output_path)

        self._logger.info(
            "Completed Binance OHLCV download: rows=%s path=%s",
            len(frame),
            output_path,
        )
        return DownloadResult(
            data=frame,
            output_path=output_path,
            validation_report=validation_report,
        )

    def close(self) -> None:
        """Close the owned CCXT exchange instance, if any."""
        if self._exchange is not None and self._owns_exchange:
            self._exchange.close()

    def _get_exchange(self) -> CcxtOhlcvExchange:
        """Return the configured exchange or create a CCXT Binance instance."""
        if self._exchange is None:
            import ccxt  # type: ignore[import-untyped]

            self._exchange = cast(
                CcxtOhlcvExchange,
                ccxt.binance({"enableRateLimit": True}),
            )
        return self._exchange

    def _fetch_all_rows(
        self,
        exchange: CcxtOhlcvExchange,
        config: OhlcvDownloadConfig,
        since_ms: int | None,
        until_ms: int | None,
    ) -> list[list[int | float]]:
        """Fetch paginated OHLCV rows from Binance."""
        rows: list[list[int | float]] = []
        next_since_ms = since_ms

        while True:
            batch = self._fetch_with_retries(
                exchange=exchange,
                config=config,
                since_ms=next_since_ms,
            )
            if not batch:
                break

            filtered_batch = filter_until(batch, until_ms)
            rows.extend(filtered_batch)

            last_timestamp = int(batch[-1][0])
            if until_ms is not None and last_timestamp >= until_ms:
                break
            if len(batch) < config.limit:
                break

            next_since_ms = last_timestamp + 1

        return rows

    def _fetch_with_retries(
        self,
        exchange: CcxtOhlcvExchange,
        config: OhlcvDownloadConfig,
        since_ms: int | None,
    ) -> list[list[int | float]]:
        """Fetch one OHLCV page with retry handling."""
        last_error: Exception | None = None
        for attempt in range(1, config.max_retries + 1):
            try:
                return exchange.fetch_ohlcv(
                    symbol=config.symbol,
                    timeframe=config.timeframe,
                    since=since_ms,
                    limit=config.limit,
                    params={},
                )
            except Exception as exc:
                last_error = exc
                if attempt == config.max_retries:
                    break
                delay_seconds = retry_delay(config.retry_delay_seconds, attempt)
                self._logger.warning(
                    "Binance OHLCV fetch failed; retrying: symbol=%s timeframe=%s "
                    "attempt=%s max_retries=%s delay_seconds=%.2f error=%s",
                    config.symbol,
                    config.timeframe,
                    attempt,
                    config.max_retries,
                    delay_seconds,
                    exc,
                )
                self._sleep(delay_seconds)

        error_message = (
            "Binance OHLCV fetch failed after "
            f"{config.max_retries} attempts for {config.symbol} {config.timeframe}"
        )
        raise RuntimeError(error_message) from last_error

    def _validate_frame(
        self,
        config: OhlcvDownloadConfig,
        frame: pd.DataFrame,
    ) -> ValidationReport | None:
        """Validate downloaded data before persistence when configured."""
        if not config.validate_data:
            return None

        output_path = output_file_path(config)
        report = self._validator.validate(
            data=frame,
            context=ValidationContext(
                dataset_name=output_path.name,
                exchange="binance",
                symbol=config.symbol,
                timeframe=config.timeframe,
            ),
        )
        if not report.is_valid:
            self._logger.error(
                "Downloaded Binance OHLCV data failed validation: dataset=%s errors=%s",
                report.dataset_name,
                len(report.errors),
            )
            raise DataValidationError(report=report)
        return report


def normalize_datetime(value: datetime) -> datetime:
    """Normalize a datetime to UTC.

    Args:
        value: Input datetime. Naive values are treated as UTC.

    Returns:
        A timezone-aware UTC datetime.
    """
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def datetime_to_milliseconds(value: datetime) -> int:
    """Convert a datetime to a Unix timestamp in milliseconds."""
    return int(normalize_datetime(value).timestamp() * MILLISECONDS_PER_SECOND)


def retry_delay(base_delay_seconds: float, attempt: int) -> float:
    """Calculate an exponential retry delay."""
    return float(base_delay_seconds * (2 ** (attempt - 1)))


def filter_until(
    rows: Sequence[Sequence[int | float]],
    until_ms: int | None,
) -> list[list[int | float]]:
    """Filter candles to timestamps earlier than the optional upper bound."""
    if until_ms is None:
        return [list(row) for row in rows]
    return [list(row) for row in rows if int(row[0]) < until_ms]


def build_ohlcv_frame(
    rows: Sequence[Sequence[int | float]],
    symbol: str,
    timeframe: str,
) -> pd.DataFrame:
    """Build a validated OHLCV data frame from raw CCXT candles."""
    validate_ohlcv_rows(rows)
    frame = pd.DataFrame(rows, columns=OHLCV_COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    numeric_columns = ["open", "high", "low", "close", "volume"]
    frame[numeric_columns] = frame[numeric_columns].astype("float64")
    frame["symbol"] = symbol
    frame["timeframe"] = timeframe
    frame["exchange"] = "binance"
    return frame


def validate_ohlcv_rows(rows: Sequence[Sequence[int | float]]) -> None:
    """Validate raw CCXT OHLCV row shape and timestamp order."""
    previous_timestamp: int | None = None
    for row in rows:
        if len(row) != len(OHLCV_COLUMNS):
            raise ValueError(f"expected {len(OHLCV_COLUMNS)} OHLCV values, got {len(row)}")

        timestamp = int(row[0])
        if previous_timestamp is not None and timestamp < previous_timestamp:
            raise ValueError("OHLCV timestamps must be sorted in ascending order")
        previous_timestamp = timestamp


def output_file_path(config: OhlcvDownloadConfig) -> Path:
    """Build the Parquet output path for a download config."""
    symbol_slug = config.symbol.replace("/", "_").replace(":", "_")
    since_slug = date_slug(config.since) if config.since is not None else "start"
    until_slug = date_slug(config.until) if config.until is not None else "latest"
    file_name = f"{symbol_slug}_{config.timeframe}_{since_slug}_{until_slug}.parquet"
    return config.output_dir / file_name


def date_slug(value: datetime) -> str:
    """Create a stable UTC date slug for output filenames."""
    return normalize_datetime(value).strftime("%Y%m%dT%H%M%SZ")


def write_parquet(frame: pd.DataFrame, output_path: Path) -> None:
    """Write OHLCV data to Parquet, creating parent directories as needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)
