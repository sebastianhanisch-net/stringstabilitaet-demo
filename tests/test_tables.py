"""Die eingefrorenen Messreihen (data/sst_*.json): Aufbau, innere Widersprüche, Lesefunktionen.

Die Zahlen selbst werden nicht neu gerechnet (das macht `python tools/sst_make_tables.py --check` an Stichproben); hier steht, was jede Zeile erfüllen muss."""

import math

import pytest

import sst_tables as TB

ROW_KEYS = {"n", "share", "share_se", "share5", "range_median", "range_max", "onsets", "onset_q1", "onset_median", "onset_q3", "onset_n",
            "rate_std_window", "rate_std_window_n", "rate_time_window", "rate_time_window_n", "min_gap"}


def _rows(part):
    d = TB.load(part)
    return {k: v for k, v in d.items() if isinstance(v, list) and v and isinstance(v[0], dict)}


@pytest.mark.parametrize("part", ["grenze", "zeitluecke", "streuung", "acc"])
def test_jede_zeile_hat_die_pflichtfelder_und_innere_ordnung(part):
    for name, rows in _rows(part).items():
        assert rows, (part, name)
        for r in rows:
            assert ROW_KEYS <= set(r), (part, name, r.get("gap"))
            assert len(r["onsets"]) == r["n"]
            finite = [x for x in r["onsets"] if x is not None]
            assert r["onset_n"] == len(finite)
            for t, share in r["share"].items():
                assert 0.0 <= share <= 1.0 and abs(share * r["n"] - round(share * r["n"])) < 1e-6, (part, name, r.get("gap"), t)
                assert r["share5"][t] <= share + 1e-12                      # Spanne über 5 m/s ist auch über 2 m/s
                assert r["share_se"][t] == pytest.approx(math.sqrt(share * (1 - share) / r["n"]), abs=1e-6)
            if finite:
                assert r["onset_q1"] <= r["onset_median"] <= r["onset_q3"]
            else:
                assert r["onset_median"] is None


def test_alle_teile_haben_24_gepaarte_laeufe_ausser_der_zeitschrittreihe():
    for part in ("grenze", "zeitluecke", "streuung", "acc"):
        for name, rows in _rows(part).items():
            expected = 12 if name == "dt_rows" else 24
            assert {r["n"] for r in rows} == {expected}, (part, name)


def test_grenze_ist_ueber_den_horizont_monoton():
    for r in TB.load("grenze")["rows"]:
        shares = [r["share"][t] for t in ("1800", "3600", "7200", "10800")]
        assert shares == sorted(shares), r["gap"]


def test_grenze_ist_ueber_der_lueckenreihe_monoton_je_horizont():
    rows = TB.load("grenze")["rows"]
    for t in ("1800", "3600", "7200", "10800"):
        shares = [r["share"][t] for r in rows]
        assert shares == sorted(shares, reverse=True), t                     # größere Lücke, weniger Läufe mit Stau-Welle


def test_wellenreihe_hat_zwei_ringgroessen_und_negative_geschwindigkeiten_im_dichten_bereich():
    rows = TB.load("wellen")["rows"]
    assert {r["N"] for r in rows} == {40, 100}
    for r in rows:
        if r["gap"] <= 37.5:
            assert r["B_kmh"] < 0 and r["A1_kmh"] < 0 and r["C_kmh"] < 0, (r["N"], r["gap"])
        assert r["v_min"] < r["v_mean"] < r["v_max"]


def test_find_liefert_genau_eine_zeile_und_sonst_keyerror():
    rows = TB.load("grenze")["rows"]
    assert TB.find(rows, gap=40.0)["gap"] == 40.0
    with pytest.raises(KeyError):
        TB.find(rows, gap=40.1234)
    with pytest.raises(KeyError):
        TB.find(rows)                                                        # alle 25 Zeilen passen: mehrdeutig
    with pytest.raises(KeyError):
        TB.load("gibt-es-nicht")


def test_share_count_ist_ganzzahl_von_n():
    r = TB.find(TB.load("grenze")["rows"], gap=40.0)
    assert TB.share_count(r, 7200) == 6 and TB.share_count(r, 10800) == 24 and TB.share_count(r, 3600) == 0
