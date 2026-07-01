"""Custom exceptions for data validation workflows."""

from __future__ import annotations

from dataclasses import dataclass

from quant_trading.data.validation.report import ValidationReport


@dataclass(slots=True)
class DataValidationError(Exception):
    """Raised when a caller enforces a failed validation report."""

    report: ValidationReport

    def __str__(self) -> str:
        """Return a concise non-raw exception message."""
        return (
            "Dataset validation failed: "
            f"dataset={self.report.dataset_name} "
            f"errors={len(self.report.errors)} "
            f"warnings={len(self.report.warnings)}"
        )
