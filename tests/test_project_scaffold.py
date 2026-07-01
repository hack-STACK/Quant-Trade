from quant_trading import __version__
from quant_trading.cli import main


def test_package_exposes_version() -> None:
    assert __version__ == "0.1.0"


def test_cli_main_returns_success() -> None:
    assert main() == 0
