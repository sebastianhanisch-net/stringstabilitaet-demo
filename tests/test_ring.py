"""Ring-Simulation: Erhaltung, Gleichgewicht, Rate gegen Eigenwert (als Band), Zufallsströme, Auswertungsfunktionen an handgesetzten Reihen.

Zeitaussagen stehen nur als Band; keine Laufzeitschwellen."""

import math

import numpy as np
import pytest

import sst_ring as R
import sst_stability as S
from sst_idm import TABLE_I
from sst_rng import SplitMix64

N = 40


def _run(gaps, t_end, repeats=4, seed=21461211, **kw):
    return R.run_homogeneous(gaps, N, t_end, seed, repeats, **kw)


def test_anfangsstoerung_kommt_aus_splitmix64_in_dieser_reihenfolge():
    g = SplitMix64(7)
    erwartet = 0.2 * np.array([g.normal() for _ in range(2 * 5)]).reshape(2, 5)
    assert np.array_equal(R.initial_disturbance(7, 2, 5), erwartet)
    assert not np.array_equal(R.initial_disturbance(8, 2, 5), erwartet)


def test_ohne_stoerung_bleibt_das_gleichgewicht():
    init_g, init_v, T, v0 = R.homogeneous_start([30.8, 44.0], N)
    o = R.simulate(init_g, init_v, T, v0, np.zeros((2, N)), 600.0, 0.1)
    assert o["spread"].max() < 1e-9


def test_summe_der_luecken_bleibt_und_kein_auffahren():
    o = _run([30.8], 1800.0, 2)
    L = o["L"][:, None]
    gaps = np.mod(np.roll(o["x"], -1, axis=1) - o["x"], L) - TABLE_I.length
    assert np.allclose(gaps.sum(axis=1), (L[:, 0] - N * TABLE_I.length), atol=1e-6)
    assert o["min_gap"].min() > 0.0


def test_welle_bei_30_8_m_rate_im_band_um_den_eigenwert():
    o = _run([30.8], 3600.0, 4)
    rates = [R.fit_rate_std_window(o["std"][i]) for i in range(4)]
    ev = S.ring_growth(N, 30.8)
    assert abs(np.median(rates) / ev - 1) < 0.05                      # Fenster Std 0,05 bis 2 m/s, dt 0,1 s
    assert o["spread"][:, -1].min() > 10.0                            # in 4 von 4 Läufen Stau-Welle nach 3600 s


def test_ueber_der_grenze_klingt_die_stoerung_ab():
    o = _run([44.0], 3600.0, 4)
    assert o["spread"][:, -1].max() < 0.05
    assert o["spread"][:, -1].max() < o["spread"][:, 100:400].max()


def test_zeitluecke_bei_fester_luecke_30_m_t_1_0_stabil_t_1_4_welle():
    init_g, init_v, T, v0 = R.homogeneous_start([30.0] * 4, N, TABLE_I, np.full((4, N), 1.0))
    noise = R.initial_disturbance(21461216, 4, N)
    stabil = R.simulate(init_g, init_v, T, v0, noise, 3600.0, 0.1)
    init_g, init_v, T, v0 = R.homogeneous_start([30.0] * 4, N, TABLE_I, np.full((4, N), 1.4))
    welle = R.simulate(init_g, init_v, T, v0, noise, 3600.0, 0.1)
    assert stabil["spread"][:, -1].max() < 1.0 and welle["spread"][:, -1].min() > 10.0


def test_faktor_10_in_der_anfangsstoerung_verschiebt_den_einsatz_um_ln10_durch_rate():
    noise = R.initial_disturbance(21461211, 1, N)
    first = []
    for scale in (0.1, 1.0):
        init_g, init_v, T, v0 = R.homogeneous_start([37.0], N)
        o = R.simulate(init_g, init_v, T, v0, noise * scale, 3600.0, 0.1)
        first.append(float(np.argmax(o["std"][0] > 0.3)))
    expected = math.log(10) / S.ring_growth(N, 37.0)
    assert abs((first[0] - first[1]) - expected) < 0.1 * expected


def test_kleineres_dt_aendert_die_rate_nur_im_band():
    r = []
    for dt in (0.1, 0.05):
        o = _run([30.8], 3600.0, 4, dt=dt)
        r.append(np.median([R.fit_rate_std_window(o["std"][i]) for i in range(4)]))
    assert abs(r[0] / r[1] - 1) < 0.1


# --- Zufallsströme -------------------------------------------------------------------------------------------------------------

def test_geschwindigkeitsrauschen_haengt_nicht_an_den_anderen_ringen():
    """Jeder Ring bekommt dieselben Zahlen, egal mit welchen anderen er zusammen läuft (zählerbasierter Strom)."""
    a = R.velocity_noise(5, np.array([0, 1, 2]), 0, 50, 8)
    b = R.velocity_noise(5, np.array([2]), 0, 50, 8)
    assert np.array_equal(a[:, 2:3, :], b)
    c = R.velocity_noise(5, np.array([0, 1, 2]), 20, 10, 8)
    assert np.array_equal(a[20:30], c)                                # Block-Grenzen ändern nichts
    assert not np.array_equal(a, R.velocity_noise(6, np.array([0, 1, 2]), 0, 50, 8))


def test_geschwindigkeitsrauschen_ist_standardnormal_im_band():
    z = R.velocity_noise(11, np.arange(20), 0, 500, 40)
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1.0) < 0.01
    assert abs(((z - z.mean()) ** 3).mean()) < 0.03 and abs((z**4).mean() - 3.0) < 0.1      # Schiefe 0, Wölbung 3 (Band)
    assert abs(np.corrcoef(z[:-1].ravel(), z[1:].ravel())[0, 1]) < 0.01                       # Schritte nicht korreliert


def test_lauf_mit_rauschen_ist_unabhaengig_von_der_zusammenstellung():
    ein = R.run_homogeneous([37.0], N, 300.0, 21461211, 3, sigma_a=0.05, noise_seed=9)
    zwei = R.run_homogeneous([37.0, 44.0], N, 300.0, 21461211, 3, sigma_a=0.05, noise_seed=9)
    assert np.allclose(ein["std"], zwei["std"][:3], rtol=1e-9, atol=1e-12)


def test_rauschen_verkuerzt_die_einsatzzeit_bei_37_m():
    ohne = _run([37.0], 3600.0, 6)
    mit = R.run_homogeneous([37.0], N, 3600.0, 21461211, 6, sigma_a=0.05, noise_seed=9)
    o0, o1 = R.onset_times(ohne["spread"]), R.onset_times(mit["spread"])
    assert np.nanmedian(o1) < np.nanmedian(o0)                         # Zweig-Test: σ_a > 0 ändert das Ergebnis
    assert not np.array_equal(ohne["std"], mit["std"])


def test_ohne_rauschen_gilt_sigma_null_exakt():
    a = R.run_homogeneous([37.0], N, 120.0, 21461211, 2, sigma_a=0.0, noise_seed=1)
    b = R.run_homogeneous([37.0], N, 120.0, 21461211, 2, sigma_a=0.0, noise_seed=2)
    assert np.array_equal(a["std"], b["std"])


def test_heterogene_fahrer_streuen_wie_verlangt_und_aendern_das_ergebnis():
    T, v0 = R.heterogeneous_draws(21461212, 24, N, 0.1)
    assert abs(T.mean() / TABLE_I.T - 1) < 0.02 and abs(T.std() / TABLE_I.T - 0.1) < 0.02
    assert abs(v0.std() / TABLE_I.v0 - 0.1) < 0.02
    T0, v00 = R.heterogeneous_draws(21461212, 24, N, 0.0)
    assert np.all(T0 == TABLE_I.T) and np.all(v00 == TABLE_I.v0)
    init_g, init_v, Tm, v0m = R.homogeneous_start([37.0] * 24, N, TABLE_I, T, v0)
    het = R.simulate(init_g, init_v, Tm, v0m, np.zeros((24, N)), 1200.0, 0.1)
    assert het["spread"][:, -1].max() > 0.01                          # ohne Störung bleibt der homogene Ring ruhig, der heterogene nicht


# --- Auswertungsfunktionen an handgesetzten Reihen -----------------------------------------------------------------------------

def test_einsatzzeit_und_anteil_an_handgesetzten_reihen():
    spread = np.zeros((3, 10))
    spread[0, 4] = 2.5                    # Sekunde 5
    spread[1, 2] = 2.0                    # genau 2,0 ist keine Überschreitung
    assert R.onset_times(spread)[0] == 5.0 and math.isnan(R.onset_times(spread)[1]) and math.isnan(R.onset_times(spread)[2])
    share, se = R.share_with_wave(np.array([3.0, 0.0, 2.0, 5.0]))
    assert share == 0.5 and se == pytest.approx(0.25)
    assert R.quartiles(np.array([1.0, 2.0, 3.0, 4.0, float("nan")])) == (1.75, 2.5, 3.25, 4)
    assert math.isnan(R.quartiles(np.array([float("nan")]))[1])


def test_fensterspanne_nimmt_das_300_s_fenster():
    vmax = np.zeros((1, 600))
    vmin = np.zeros((1, 600))
    vmax[0, 100] = 9.0                    # außerhalb des Fensters [300, 600)
    vmax[0, 400], vmin[0, 450] = 3.0, -1.0
    assert R.window_range(vmax, vmin, 600.0)[0] == 4.0


def test_ratenfit_findet_die_steigung_einer_exponentialreihe():
    t = np.arange(0, 3000)
    std = 1e-3 * np.exp(0.004 * t)
    assert R.fit_rate_std_window(std) == pytest.approx(0.004, rel=1e-6)
    std2 = 0.05 * np.exp(-0.002 * np.arange(7200)) + 0.0                       # fallend: Zeitfenster liefert die negative Rate
    assert R.fit_rate_time_window(std2) == pytest.approx(-0.002, rel=1e-6)
    assert math.isnan(R.fit_rate_time_window(np.full(7200, 3.0)))               # über max_std: nicht mehr linear
    assert math.isnan(R.fit_rate_std_window(np.full(100, 5.0)))                 # nie im Fenster


@pytest.mark.parametrize("n,gap,T", [(10, 15.0, 0.8), (100, 60.0, 2.4), (10, 60.0, 2.4), (100, 15.0, 0.8)])
def test_regler_raender_laufen_ohne_auffahren(n, gap, T):
    init_g, init_v, Tm, v0 = R.homogeneous_start([gap], n, TABLE_I, np.full((1, n), T))
    o = R.simulate(init_g, init_v, Tm, v0, R.initial_disturbance(3, 1, n), 200.0, 0.1)
    assert np.isfinite(o["std"]).all() and o["min_gap"][0] > 0.0
