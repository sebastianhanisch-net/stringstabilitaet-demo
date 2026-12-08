"""Kopier-Test: `sst_rng.py` ist die unveränderte Kopie der Vorlage `tools/templates/rng_splitmix64_exact.py` des Website-Repos (eigenständig, kein Import aus anderen Demos).

Der gespeicherte Hash prüft immer; liegt die Vorlage daneben, wird zusätzlich Byte für Byte verglichen (der Vergleich überspringt sich sonst, der Hash-Test nicht)."""

import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RNG_SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"
TEMPLATE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def _normalised(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def test_rng_hat_den_gespeicherten_hash():
    assert hashlib.sha256(_normalised(ROOT / "sst_rng.py")).hexdigest() == RNG_SHA256


def test_rng_stimmt_mit_der_vorlage_ueberein_falls_vorhanden():
    if not TEMPLATE.is_file():
        pytest.skip("Vorlage nicht im Nachbarordner (andere Umgebung); der Hash-Test oben läuft trotzdem")
    assert _normalised(ROOT / "sst_rng.py") == _normalised(TEMPLATE)


def test_splitmix64_referenzwert():
    """Erster Wert für Zufalls-Seed 0 (Literaturwert aus der veröffentlichten Referenzimplementierung, Stufe G)."""
    from sst_rng import SplitMix64

    assert SplitMix64(0).next_u64() == 0xE220A8397B1DCDAF
