"""Intelligent-Driver-Modell (IDM) nach Treiber, Hennecke und Helbing (2000), Parameter der Tabelle I: Beschleunigung, Gleichgewicht, Ableitungen.

Einheiten: Meter, Sekunden (Geschwindigkeit m/s). Eine Einheit je Funktion, kein versteckter Zustand.
Alle Parameter sind Annahmen (die Quellen nennen uneinheitliche Sätze); die Demo rechnet mit Tabelle I als Standard."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DELTA = 4.0          # Exponent der Wunschgeschwindigkeit (Tabelle I)
VEHICLE_LENGTH = 5.0  # l in Metern (Tabelle I)


@dataclass(frozen=True)
class IdmParams:
    """IDM-Parameter; Voreinstellung = Tabelle I (v0 120 km/h, T 1,6 s, s0 2 m, a 0,73 m/s², b 1,67 m/s², δ 4, l 5 m)."""

    v0: float = 120.0 / 3.6
    T: float = 1.6
    s0: float = 2.0
    a: float = 0.73
    b: float = 1.67
    delta: float = DELTA
    length: float = VEHICLE_LENGTH


TABLE_I = IdmParams()
VARIANT_V1 = IdmParams(T=1.5, a=1.4, b=2.0)  # zweiter, in der Literatur genannter Satz: nur als gekennzeichnete Variante


def desired_gap(v, dv, p: IdmParams = TABLE_I, T=None, s0=None):
    """Gewünschte Lücke s* = s0 + v T + v Δv / (2 √(a b)), nach unten durch s0 begrenzt (Δv = eigene minus Vordermann-Geschwindigkeit)."""
    T = p.T if T is None else T
    s0 = p.s0 if s0 is None else s0
    return np.maximum(s0 + v * T + v * dv / (2.0 * math.sqrt(p.a * p.b)), s0)


def accel(v, s, dv, p: IdmParams = TABLE_I, T=None, v0=None):
    """IDM-Beschleunigung a [1 − (v/v0)^δ − (s*/s)²]; T und v0 dürfen je Fahrzeug als Array übergeben werden."""
    v0 = p.v0 if v0 is None else v0
    return p.a * (1.0 - (v / v0) ** p.delta - (desired_gap(v, dv, p, T) / s) ** 2)


def equilibrium_speed(s, p: IdmParams = TABLE_I, T=None, v0=None):
    """Gleichgewichtsgeschwindigkeit bei Nettolücke s: Lösung von (s0 + v T)/s = √(1 − (v/v0)^δ), Bisektion (vektorisiert); 0 für s ≤ s0."""
    T = p.T if T is None else T
    v0 = p.v0 if v0 is None else v0
    s = np.asarray(s, dtype=float)
    lo = np.zeros_like(s)
    hi = np.broadcast_to(np.asarray(v0, dtype=float), s.shape).copy()
    top = hi.copy()
    Tb = np.broadcast_to(np.asarray(T, dtype=float), s.shape)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        positive = 1.0 - (mid / top) ** p.delta - ((p.s0 + mid * Tb) / np.maximum(s, 1e-12)) ** 2 > 0
        lo = np.where(positive, mid, lo)
        hi = np.where(positive, hi, mid)
    return np.where(s <= p.s0, 0.0, 0.5 * (lo + hi))


def equilibrium_gap(v, p: IdmParams = TABLE_I, T=None):
    """Gleichgewichtslücke s_e(v) = (s0 + v T)/√(1 − (v/v0)^δ) (Gl. 8 des Aufsatzes)."""
    T = p.T if T is None else T
    return (p.s0 + v * T) / np.sqrt(1.0 - (v / p.v0) ** p.delta)


def equilibrium_flow(gap, p: IdmParams = TABLE_I, T=None):
    """Fluss im Gleichgewicht in Fahrzeugen je Stunde: Q = v / (s + l)."""
    return equilibrium_speed(gap, p, T) / (np.asarray(gap, dtype=float) + p.length) * 3600.0


def density_per_km(gap, p: IdmParams = TABLE_I):
    """Dichte in Fahrzeugen je km bei Nettolücke gap: 1000 / (s + l)."""
    return 1000.0 / (np.asarray(gap, dtype=float) + p.length)


def jam_density_per_km(p: IdmParams = TABLE_I):
    """Staudichte 1/(l + s0) in Fahrzeugen je km (Stillstand mit Lücke s0)."""
    return 1000.0 / (p.length + p.s0)


def jam_branch_speed_kmh(p: IdmParams = TABLE_I, T=None):
    """Steigung dQ/dρ des Staudichte-Asts im Fundamentaldiagramm des IDM: −(l + s0)/T in km/h (aus dem Gleichgewicht nahe v = 0)."""
    T = p.T if T is None else T
    return -(p.length + p.s0) / T * 3.6


def partials(s, v, p: IdmParams = TABLE_I, T=None):
    """Ableitungen (f_s, f_v, f_Δv) der Beschleunigung nach Lücke, eigener Geschwindigkeit und Annäherungsgeschwindigkeit, am Gleichgewicht Δv = 0 (analytisch)."""
    T = p.T if T is None else T
    sstar = p.s0 + v * T
    fs = 2.0 * p.a * sstar**2 / s**3
    fv = p.a * (-p.delta * v ** (p.delta - 1.0) / p.v0**p.delta - 2.0 * sstar * T / s**2)
    fdv = -p.a * sstar * v / (s**2 * math.sqrt(p.a * p.b))
    return fs, fv, fdv
