"""Eckfall-Matrix über die Regler (DEMO-PLAYBOOK 1d): jeder Regler auf Minimum und Maximum, dazu alle Minima und alle Maxima zugleich; dazu Entartungen des Kerns."""

import os
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import sst_presets as P
import sst_ring as R
import sst_stability as S
from sst_idm import TABLE_I

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
REGLER_ARTEN = ("slider", "select_slider", "number_input")


def _widget(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def _run(**werte):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    for key, value in werte.items():
        _widget(at, key).set_value(value)
    at.run()
    return at


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
@pytest.mark.parametrize("rand", ["lo", "hi"])
def test_jeder_regler_am_minimum_und_maximum(state_key, rand):
    spec = P.SETTING_SPECS[state_key]
    at = _run(**{state_key: getattr(spec, rand)})
    assert not at.exception, [str(e) for e in at.exception]
    assert at.markdown  # die Seite wird bis zum Ende gezeichnet


@pytest.mark.parametrize("rand", ["lo", "hi"])
def test_alle_regler_zugleich_am_rand(rand):
    at = _run(**{k: getattr(s, rand) for k, s in P.SETTING_SPECS.items()})
    assert not at.exception, [str(e) for e in at.exception]


def test_kleinster_ring_mit_kleinster_luecke_hat_endliche_werte():
    assert np.isfinite(S.ring_growth(10, 15.0)) and np.isfinite(S.ring_critical_gap(10))
    assert S.ring_mode_rates(10, 15.0).shape == (5,)
    assert S.ring_mode_rates(11, 30.0).shape == (5,)          # ungerade N: Moden 1 … 5


def test_entartete_ringe_haben_null_bzw_eine_welle():
    assert S.ring_mode_rates(2, 30.0).shape == (1,)
    assert S.ring_mode_rates(1, 30.0).shape == (0,)


def test_stillstand_bei_luecke_gleich_s0_ist_das_gleichgewicht():
    from sst_idm import accel, equilibrium_speed

    assert float(equilibrium_speed(np.array([TABLE_I.s0]))[0]) == 0.0         # Lücke gleich s0: nur Stillstand ist Gleichgewicht
    assert float(equilibrium_speed(np.array([1.0]))[0]) == 0.0
    assert abs(accel(0.0, TABLE_I.s0, 0.0)) < 1e-12


def test_ohne_anfangsstoerung_bleibt_der_stabile_ring_ruhig():
    init_g, init_v, T, v0 = R.homogeneous_start([44.0], 40)
    o = R.simulate(init_g, init_v, T, v0, np.zeros((1, 40)), 100.0)
    assert o["spread"].max() < 1e-9
