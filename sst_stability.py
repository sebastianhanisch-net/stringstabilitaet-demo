"""Lineare Stabilität des IDM-Rings und des unendlichen Strangs, aus den Ableitungen am Gleichgewicht.

Zwei Verdikt-Größen, die man nicht verwechseln darf:
* **Ring mit N Fahrzeugen:** nur die Wellenzahlen m = 1 … N/2 kommen vor; der größte Realteil der Eigenwerte ist die Wachstumsrate je Sekunde.
* **Strang (N → ∞):** Bedingung f_v²/2 + f_v f_Δv − f_s ≥ 0 für |G(iω)| ≤ 1 bei allen Frequenzen. Das ist die Umformung der allgemeinen linearen Stringstabilitätsbedingung b² − c² > 2a
  (arXiv 1911.11805, Gl. 7, mit b = f_v + f_Δv, c = −f_Δv; Handrechnung, Stufe T), keine Formel aus dem IDM-Originalaufsatz.
Das Verdikt der Demo kommt aus dem Ring; der Strang steht als Zweitzeile."""

from __future__ import annotations

import numpy as np

from sst_idm import TABLE_I, IdmParams, equilibrium_speed, partials


def _derivatives(gap: float, p: IdmParams, T):
    v = float(equilibrium_speed(np.array([gap]), p, T)[0])
    return partials(gap, v, p, T)


def string_margin(gap: float, p: IdmParams = TABLE_I, T=None) -> float:
    """Rand f_v²/2 + f_v f_Δv − f_s am Gleichgewicht bei Nettolücke gap; ≥ 0 heißt stringstabil (Strang)."""
    fs, fv, fdv = _derivatives(gap, p, T)
    return fv**2 / 2.0 + fv * fdv - fs


def ring_mode_rates(N: int, gap: float, p: IdmParams = TABLE_I, T=None) -> np.ndarray:
    """Wachstumsraten (je s) der Ringmoden m = 1 … N/2: größter Realteil der Eigenwerte von [[0, z − 1], [f_s, f_v + f_Δv − f_Δv z]], z = e^(−2πi m/N)."""
    fs, fv, fdv = _derivatives(gap, p, T)
    m = np.arange(1, N // 2 + 1)
    z = np.exp(-2j * np.pi * m / N)
    d = fv + fdv - fdv * z
    root = np.sqrt(d**2 + 4.0 * fs * (z - 1.0) + 0j)
    return np.maximum(((d + root) / 2.0).real, ((d - root) / 2.0).real)


def ring_growth(N: int, gap: float, p: IdmParams = TABLE_I, T=None) -> float:
    """Größte Wachstumsrate je Sekunde des N-Rings (positiv: die Anfangsstörung wächst)."""
    return float(ring_mode_rates(N, gap, p, T).max())


def ring_fastest_mode(N: int, gap: float, p: IdmParams = TABLE_I, T=None) -> int:
    """Wellenzahl m der am schnellsten wachsenden Mode (m Wellenberge auf dem Ring)."""
    return int(np.argmax(ring_mode_rates(N, gap, p, T))) + 1


def _bisect(unstable_below, lo: float, hi: float, steps: int = 70) -> float:
    """Vorzeichenwechsel zwischen lo (instabil) und hi (stabil); unstable_below(x) ist wahr, solange x instabil ist."""
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if unstable_below(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ring_critical_gap(N: int, p: IdmParams = TABLE_I, T=None, lo: float = 8.0, hi: float = 150.0) -> float:
    """Kleinste Nettolücke ≥ lo, ab der alle Moden des N-Rings abklingen (Bisektion auf die Rate 1e-12)."""
    return _bisect(lambda g: ring_growth(N, g, p, T) > 1e-12, lo, hi)


def string_critical_gap(p: IdmParams = TABLE_I, T=None, lo: float = 3.0, hi: float = 200.0) -> float:
    """Kritische Nettolücke des Strangs (N → ∞): Vorzeichenwechsel des Rands."""
    return _bisect(lambda g: string_margin(g, p, T) < 0, lo, hi)


def critical_time_gap(gap: float, N: int | None, p: IdmParams = TABLE_I, lo: float = 0.2, hi: float = 3.0) -> float:
    """Größte Zeitlücke T bei **fester Nettolücke**, bis zu der der Verkehr stabil ist (N = None: Strang, sonst Ring); darüber instabil."""
    if N is None:
        return _bisect_stable_below(lambda T: string_margin(gap, p, T) >= 0, lo, hi)
    return _bisect_stable_below(lambda T: ring_growth(N, gap, p, T) <= 1e-12, lo, hi)


def _bisect_stable_below(stable, lo: float, hi: float, steps: int = 60) -> float:
    """Grenze, unterhalb derer stable(x) wahr ist (lo stabil, hi instabil)."""
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if stable(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def string_margin_at_speed(v: float, T: float, p: IdmParams = TABLE_I) -> float:
    """Strang-Rand bei **fester Geschwindigkeit** v und Zeitlücke T (die Lücke ist dann die Gleichgewichtslücke (s0 + vT)/√(1 − (v/v0)^δ))."""
    gap = (p.s0 + v * T) / np.sqrt(1.0 - (v / p.v0) ** p.delta)
    return string_margin(float(gap), p, T)


def max_ring_rate(N: int, T: float, p: IdmParams = TABLE_I, gaps=None) -> float:
    """Größte Wachstumsrate des N-Rings über Lücken von 8 bis 60 m (Raster 0,25 m) bei Zeitlücke T."""
    gaps = np.arange(8.0, 60.0001, 0.25) if gaps is None else gaps
    return max(ring_growth(N, float(g), p, T) for g in gaps)


def frequency_gain(fs: float, fv: float, fdv: float, omega=None) -> tuple[np.ndarray, np.ndarray]:
    """Betrag des Frequenzgangs Folger/Vordermann |G(iω)| = |(f_s − f_Δv iω)/(f_s − ω² − (f_v + f_Δv) iω)|; ≤ 1 für alle ω heißt stringstabil."""
    w = np.logspace(-3, 1.3, 4000) if omega is None else np.asarray(omega, dtype=float)
    s = 1j * w
    return w, np.abs((fs - fdv * s) / (s**2 - (fv + fdv) * s + fs))


def idm_frequency_gain(gap: float, p: IdmParams = TABLE_I, T=None) -> tuple[np.ndarray, np.ndarray]:
    """|G(iω)| des IDM am Gleichgewicht bei Nettolücke gap."""
    return frequency_gain(*_derivatives(gap, p, T))
