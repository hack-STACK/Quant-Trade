"""Command-line entrypoints for the Quant Trading system."""

from __future__ import annotations

import logging

LOGGER = logging.getLogger(__name__)


def main() -> int:
    """Run the scaffold entrypoint without executing trading logic.

    Returns:
        Process exit status code.
    """
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
    )
    LOGGER.info("Quant Trading system scaffold is ready.")
    return 0
