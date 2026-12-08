"""Lädt die eingefrorenen Messreihen (data/sst_<teil>.json, Erzeuger tools/sst_make_tables.py); die App rechnet sie nicht neu."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
PARTS = ("grenze", "zeitluecke", "streuung", "acc", "wellen")


@lru_cache(maxsize=None)
def load(part: str) -> dict:
    """Inhalt einer Messreihe (unveränderlich behandeln)."""
    if part not in PARTS:
        raise KeyError(part)
    return json.loads((DATA / f"sst_{part}.json").read_text(encoding="utf-8"))


def share(row: dict, t: int) -> float:
    """Anteil der Läufe mit Stau-Welle nach t Sekunden (Fensterspanne > 2 m/s)."""
    return row["share"][str(t)]


def share_count(row: dict, t: int) -> int:
    """Zahl der Läufe von n mit Stau-Welle nach t Sekunden."""
    return round(share(row, t) * row["n"])


def find(rows: list[dict], **keys) -> dict:
    """Die eine Zeile mit diesen Schlüsselwerten (z. B. gap=40.0); KeyError, wenn keine oder mehrere passen."""
    hits = [r for r in rows if all(r.get(k) == v for k, v in keys.items())]
    if len(hits) != 1:
        raise KeyError(f"{len(hits)} Zeilen für {keys}")
    return hits[0]
