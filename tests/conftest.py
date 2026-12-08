"""Gemeinsame Fixtures: Importpfad auf den Wurzelordner und die Mini-Instanz (Handbeispiel IDM), an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sst_idm import TABLE_I  # noqa: E402


@pytest.fixture
def params():
    """Parameter der Tabelle I (Treiber, Hennecke, Helbing 2000)."""
    return TABLE_I
