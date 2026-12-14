"""Project-wide pytest configuration: markers and opt-in flags only (no shared fixtures).

pytest                       # fast unit tests only
pytest --run-integration     # + tests marked @pytest.mark.integration (need live services)
pytest --run-slow            # + tests marked @pytest.mark.slow
"""

from __future__ import annotations

import pytest

_OPT_IN = {
    "integration": ("--run-integration", "needs --run-integration (live services)"),
    "slow": ("--run-slow", "needs --run-slow"),
}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="run tests marked integration (require running services)",
    )
    parser.addoption("--run-slow", action="store_true", default=False, help="run tests marked slow")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: slow test, skipped unless --run-slow")
    config.addinivalue_line(
        "markers", "integration: needs live services, skipped unless --run-integration"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for marker, (flag, reason) in _OPT_IN.items():
        if config.getoption(flag):
            continue
        skip = pytest.mark.skip(reason=reason)
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)
