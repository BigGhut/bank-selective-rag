"""Общие фикстуры и утилиты для тестов Bank Selective RAG."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from src.stream import generate_stream

ROOT = Path(__file__).resolve().parent.parent


def load_params() -> dict[str, Any]:
    with (ROOT / "config" / "params.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def params() -> dict[str, Any]:
    return load_params()


@pytest.fixture(scope="session")
def df_small(params: dict[str, Any]):
    return generate_stream(params, n=120, seed=42)
