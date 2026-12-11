"""Shared fixtures; market-data tests are marked `market_data` and skipped without API keys."""

import os

import pytest
from dotenv import load_dotenv

from data.generate_synthetic import synthetic_cross_section
from src.crash_program import CrashProgram

load_dotenv()


def pytest_configure(config):
    config.addinivalue_line("markers", "market_data: test loads a reduced slice of real market data through data/data_loader.py")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY"):
        return
    skip = pytest.mark.skip(reason="DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    for item in items:
        if "market_data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def synth():
    return synthetic_cross_section()


@pytest.fixture(scope="session")
def program(synth):
    return CrashProgram(synth["k"], synth["c_lo"], synth["c_hi"])
