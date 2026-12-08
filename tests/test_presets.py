"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, und was die Namen und Hilfetexte behaupten (jeder Behauptung eine Rechnung)."""

import math

import pytest

import sst_constants as C
import sst_evaluation as ev
import sst_presets as P
import sst_stability as S
from sst_idm import TABLE_I, VARIANT_V1


def _settings(name):
    p = C.PRESETS[name]
    return ev.Settings(p["gap"], p["N"], p["T"], p["a"], p["b"], p["horizon"], p["seed"])


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for name, pr in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            assert spec.lo <= pr[key] <= spec.hi, (name, key)
        assert pr["horizon"] in C.HORIZONS


def test_default_preset_equals_the_default_settings():
    assert _settings("Standardfall: dichter Ring (30,8 m)") == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_standardfall_kippt_vor_dem_horizont():
    a = ev.analyse(_settings("Standardfall: dichter Ring (30,8 m)"))
    assert a.ring_rate > 0.005 and not math.isnan(a.onset) and a.onset < 1500 and a.end_range > 5


def test_nahe_der_grenze_hat_positive_rate_und_setzt_spaet_ein():
    s = _settings("Nahe der Grenze: 40 m, 7200 s")
    assert 0 < S.ring_growth(s.N, s.gap) < 0.001 and s.horizon == 7200
    a = ev.analyse(s)
    assert math.isnan(a.onset) or a.onset > 5000          # je nach Zufalls-Seed gerade eingesetzt oder noch nicht (Hilfetext)


@pytest.mark.parametrize("name", ["Über der Grenze: 44 m (kein Effekt)", "Ring stabil, Strang instabil: 42,5 m"])
def test_stabile_presets_zeigen_keine_stau_welle(name):
    a = ev.analyse(_settings(name))
    assert a.ring_rate < 0 and math.isnan(a.onset) and a.end_range < 0.01


def test_ring_stabil_strang_instabil_und_mit_n_100_instabil():
    s = _settings("Ring stabil, Strang instabil: 42,5 m")
    assert S.ring_growth(s.N, s.gap) < 0 and S.string_margin(s.gap) < 0
    assert S.ring_growth(100, s.gap) > 0                      # Hilfetext: „Mit N = 100 wäre der Ring instabil“


def test_kleine_zeitluecke_ist_ring_und_strang_stabil_mit_abstand():
    s = _settings("Kleine Zeitlücke: 30 m, T = 0,9 s (kein Effekt)")
    th = ev.theory(s)
    assert th["ring_rate"] < -0.005 and th["string_margin"] > 0.003
    assert S.ring_growth(40, 30.0, TABLE_I, 1.2) > 0                                   # ab T = 1,2 s instabil (Hilfetext)
    a = ev.analyse(s)
    assert math.isnan(a.onset)


def test_variante_v1_verschiebt_die_grenze_nach_unten_und_ist_bei_30_m_stabil():
    s = _settings("Variante: zweiter Parametersatz (V1)")
    assert (s.T, s.a, s.b) == (VARIANT_V1.T, VARIANT_V1.a, VARIANT_V1.b)
    th = ev.theory(s)
    assert th["ring_crit"] < S.ring_critical_gap(40) - 15 and th["ring_crit"] < s.gap and th["ring_rate"] < 0
