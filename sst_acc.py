"""Das ACC-Gesetz der Demo (ein einziges, selbst gewähltes Gesetz, kein Serienfahrzeug) und das gemischte Gleichgewicht eines Rings mit ACC-Fahrzeugen.

Gesetz (vollständig): a_ACC = k_s (s − s0a − h v) + k_v (v_vor − v), Eingaben s, v, v_vor um τ verzögert, a auf [−4, 2] m/s² begrenzt;
Notbremsschicht bei Annäherung (Δv = v − v_vor > 0, aktuelle Eingaben): a ≤ max(−Δv²/(2 (s − 2 m)), −9 m/s²).
Das ACC hat sein **eigenes Gleichgewicht** s = s0a + h v. „h“ ist hier die **Reglersteigung** (Lückenzuwachs je m/s), nicht die tatsächliche Zeitlücke (s0a + h v)/v.
Die Parameter sind Annahmen dieser Demo; es gibt keine Aussage über handelsübliche Systeme."""

from __future__ import annotations

import math

import numpy as np

from sst_idm import TABLE_I, IdmParams, equilibrium_gap

KS = 0.1            # 1/s²: Gewicht des Lückenfehlers
KV = 0.4            # 1/s: Gewicht der Relativgeschwindigkeit
S0A = 2.0           # m: Lücke bei Stillstand
TAU = 0.3           # s: Verzug der Eingaben
A_MAX, A_MIN = 2.0, -4.0   # m/s²: Begrenzung des Reglers
A_BRAKE = -9.0      # m/s²: stärkste Notbremsung
S_SAFE = 2.0        # m: Restlücke, auf die die Notbremsschicht zielt
H_STABLE, H_UNSTABLE = 2.4, 1.0   # die beiden gemessenen Reglersteigungen der eingefrorenen Reihe


def command(gap, v, v_lead, h: float, ks: float = KS, kv: float = KV, s0a: float = S0A):
    """Reglerbefehl vor der Begrenzung: k_s (s − s0a − h v) + k_v (v_vor − v)."""
    return ks * (gap - s0a - h * v) + kv * (v_lead - v)


def acceleration(delayed, current, h: float):
    """Beschleunigung des ACC-Fahrzeugs: Befehl aus den verzögerten Eingaben, auf [−4, 2] begrenzt, bei Annäherung durch die Notbremsschicht (aktuelle Eingaben) gedeckelt.

    delayed und current sind Tupel (Lücke, Geschwindigkeit, Vordermann-Geschwindigkeit)."""
    g_o, v_o, lv_o = delayed
    a_cmd = np.clip(command(g_o, v_o, lv_o, h), A_MIN, A_MAX)
    g_c, v_c, lv_c = current
    dv = v_c - lv_c
    a_safe = np.maximum(-(dv**2) / (2.0 * np.maximum(g_c - S_SAFE, 0.3)), A_BRAKE)
    return np.where(dv > 0, np.minimum(a_cmd, a_safe), a_cmd)


def min_slope(ks: float = KS, kv: float = KV) -> float:
    """Kleinste stringstabile Reglersteigung h_min = (√(k_v² + 2 k_s) − k_v)/k_s (Kleinsignal, ohne Verzug), aus k_s h²/2 + k_v h − 1 ≥ 0."""
    return (math.sqrt(kv**2 + 2.0 * ks) - kv) / ks


def slope_margin(h: float, ks: float = KS, kv: float = KV) -> float:
    """Rand k_s h²/2 + k_v h − 1 (≥ 0: stringstabil, ohne Verzug)."""
    return ks * h**2 / 2.0 + kv * h - 1.0


def frequency_gain(h: float, tau: float = TAU, ks: float = KS, kv: float = KV, omega=None):
    """Betrag des Frequenzgangs |G(iω)| Folger/Vordermann des linearen ACC mit Verzug τ auf der ganzen rechten Seite."""
    w = np.logspace(-3, 1.3, 4000) if omega is None else np.asarray(omega, dtype=float)
    s = 1j * w
    D = np.exp(-s * tau)
    fs, fv, fdv = ks, -ks * h, -kv
    return w, np.abs(D * (fs - fdv * s) / (s**2 + D * fs - D * (fv + fdv) * s))


def mixed_equilibrium_speed(mean_gap: float, N: int, K: int, h: float, p: IdmParams = TABLE_I) -> float:
    """Gemeinsame Gleichgewichtsgeschwindigkeit eines Rings mit K ACC- und N − K IDM-Fahrzeugen bei mittlerer Nettolücke mean_gap:
    (N − K) s_IDM(v) + K (s0a + h v) = N · mean_gap (Bisektion)."""
    lo, hi = 0.0, p.v0 * (1 - 1e-12)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        total = (N - K) * float(equilibrium_gap(mid, p)) + K * (S0A + h * mid)
        if total < N * mean_gap:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mixed_gaps(mean_gap: float, N: int, K: int, h: float, p: IdmParams = TABLE_I) -> dict:
    """Gemischtes Gleichgewicht: Geschwindigkeit, Lücke der IDM-Fahrer, Lücke der ACC-Fahrer und deren tatsächliche Zeitlücke."""
    v = mixed_equilibrium_speed(mean_gap, N, K, h, p)
    return {
        "v": v,
        "gap_idm": float(equilibrium_gap(v, p)),
        "gap_acc": S0A + h * v,
        "headway_acc": (S0A + h * v) / v if v > 0 else float("nan"),
    }


def acc_columns(N: int, K: int) -> list[int]:
    """Plätze der K ACC-Fahrzeuge, gleichmäßig auf den Ring verteilt."""
    return [int(round(i * N / K)) % N for i in range(K)] if K else []
