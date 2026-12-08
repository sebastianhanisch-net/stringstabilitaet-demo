"""Simulation des IDM auf dem Ring: viele Ringe parallel (vektorisiert), ballistisches Update, Start im Gleichgewicht plus Positionsrauschen.

* **Ring:** N Fahrzeuge, Länge L = Σ (Lücke + l), Fahrzeug i folgt Fahrzeug i + 1 (zyklisch). Alle Größen in m und s.
* **Anfangsstörung:** Positionsrauschen σ = 0,2 m (Normalzahlen aus `sst_rng`, SplitMix64 mit exaktem Logarithmus: auf jeder Plattform bitgleich).
* **Geschwindigkeitsrauschen** (optional): je Schritt dv = σ_a √dt · N(0, 1), Einheit von σ_a: m/s^1,5 (Wiener-Rauschen auf der Geschwindigkeit). Die Normalzahlen kommen aus einem
  zählerbasierten SplitMix64 (vektorisiert, Zähler = Ring, Schritt, Fahrzeug); jeder Ring bekommt dieselben Zahlen, egal mit welchen anderen Ringen er gemeinsam läuft.
  Die Umwandlung in Normalzahlen benutzt `numpy.log` und `numpy.cos`: auf verschiedenen Plattformen kann die letzte Binärstelle abweichen, deshalb prüfen die Tests hier Bänder.
* **Stau-Welle** := Spanne max − min der Geschwindigkeit über alle Fahrzeuge in einem 300-s-Fenster > 2 m/s. **Einsatzzeit** := erste Sekunde mit Momentaufnahme-Spanne > 2 m/s."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import sst_acc
from sst_idm import TABLE_I, IdmParams, equilibrium_speed
from sst_rng import SplitMix64

POS_NOISE_SD = 0.2          # m: Standardabweichung der Anfangsstörung
WAVE_THRESHOLD = 2.0        # m/s: Schwelle der Spanne für „Stau-Welle“
WINDOW_S = 300.0            # s: Fenster der Spanne am Ende
STEP_STRIDE = 1 << 20       # Zählerabstand je Ring im Rauschstrom (größer als jede erlaubte Schrittzahl)
_MASK_OVER = {"over": "ignore"}
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def initial_disturbance(seed: int, rings: int, N: int, sd: float = POS_NOISE_SD) -> np.ndarray:
    """Positionsrauschen (rings × N) in m: sd · Normalzahlen aus SplitMix64 (Zufalls-Seed `seed`)."""
    g = SplitMix64(seed)
    return sd * np.array([g.normal() for _ in range(rings * N)]).reshape(rings, N)


def heterogeneous_draws(seed: int, rings: int, N: int, rel_sd: float, p: IdmParams = TABLE_I) -> tuple[np.ndarray, np.ndarray]:
    """Zeitlücke T und Wunschgeschwindigkeit v0 je Fahrzeug, normalverteilt mit Streuung rel_sd · Mittelwert (nach unten bei 20 % des Mittels abgeschnitten)."""
    g = SplitMix64(seed)
    z = np.array([g.normal() for _ in range(2 * rings * N)]).reshape(2, rings, N)
    T = np.maximum(p.T * (1.0 + rel_sd * z[0]), 0.2 * p.T)
    v0 = np.maximum(p.v0 * (1.0 + rel_sd * z[1]), 0.2 * p.v0)
    return T, v0


def _mix(z: np.ndarray) -> np.ndarray:
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _uniform(seed: int, counters: np.ndarray) -> np.ndarray:
    """Gleichverteilte Zahlen in (0, 1) aus SplitMix64 mit Zähler (u64 → 53 Bit, Mittelpunkt)."""
    state = np.uint64(seed & ((1 << 64) - 1)) + (counters + np.uint64(1)) * _GOLDEN
    return ((_mix(state) >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)


def velocity_noise(seed: int, ring_ids: np.ndarray, step0: int, n_steps: int, N: int) -> np.ndarray:
    """Standardnormalzahlen (n_steps × Ringe × N) des Geschwindigkeitsrauschens für die Schritte step0 … step0 + n_steps − 1 (Box-Muller, zählerbasiert)."""
    with np.errstate(**_MASK_OVER):
        ring = np.asarray(ring_ids, dtype=np.uint64)[None, :, None]
        step = (np.arange(step0, step0 + n_steps, dtype=np.uint64))[:, None, None]
        veh = np.arange(N, dtype=np.uint64)[None, None, :]
        base = ((ring * np.uint64(STEP_STRIDE) + step) * np.uint64(N) + veh) * np.uint64(2)
        u1 = _uniform(seed, base)
        u2 = _uniform(seed, base + np.uint64(1))
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)


@dataclass
class AccConfig:
    """K ACC-Fahrzeuge (Spalten `cols`) mit Reglersteigung h; Verzug und Gesetz stehen in `sst_acc`."""

    cols: list[int]
    h: float
    tau: float = sst_acc.TAU


def homogeneous_start(gaps, N: int, p: IdmParams = TABLE_I, T=None, v0=None):
    """Startzustand im Gleichgewicht: Lücken (R × N) und Geschwindigkeiten (R × N) für Ringe mit mittlerer Nettolücke gaps (R,)."""
    gaps = np.asarray(gaps, dtype=float)
    R = len(gaps)
    g = np.repeat(gaps[:, None], N, axis=1)
    T = np.full((R, N), p.T) if T is None else T
    v0 = np.full((R, N), p.v0) if v0 is None else v0
    v = equilibrium_speed(g, p, T, v0)
    return g, v, T, v0


def acc_start(mean_gap: float, N: int, K: int, h: float, rings: int, p: IdmParams = TABLE_I):
    """Startzustand eines gemischten Rings (K ACC-Fahrzeuge, gleichmäßig verteilt) im gemeinsamen Gleichgewicht: Lücken, Geschwindigkeiten, Zeitlücken T, Wunschgeschwindigkeiten (alle rings × N)."""
    mixed = sst_acc.mixed_gaps(mean_gap, N, K, h, p)
    gaps = np.full(N, mixed["gap_idm"])
    for c in sst_acc.acc_columns(N, K):
        gaps[c] = mixed["gap_acc"]
    return (np.tile(gaps, (rings, 1)), np.full((rings, N), mixed["v"]), np.full((rings, N), p.T), np.full((rings, N), p.v0))


def simulate(
    init_gaps,
    init_v,
    T,
    v0,
    pos_noise,
    t_end: float,
    dt: float = 0.1,
    p: IdmParams = TABLE_I,
    sigma_a: float = 0.0,
    noise_seed: int = 0,
    ring_ids=None,
    acc: AccConfig | None = None,
    snapshot_every: float | None = None,
    snapshot_from: float = 0.0,
    snapshot_rows=None,
    coarse_every: float | None = None,
):
    """Simuliert R Ringe zugleich (Arrays R × N). Rückgabe: dict mit Je-Sekunde-Reihen `spread`, `vmax`, `vmin`, `std` (R × Sekunden), `min_gap` (R, kleinste Lücke zu den
    Aufzeichnungszeitpunkten), Endzustand `x`, `v`, `L` und, wenn verlangt, Momentaufnahmen `snap_t`, `snap_v`, `snap_x` (Zeit × ausgewählte Ringe × N)."""
    init_gaps = np.asarray(init_gaps, dtype=float)
    R, N = init_gaps.shape
    l = p.length
    L = (init_gaps + l).sum(axis=1)[:, None]
    x = np.concatenate([np.zeros((R, 1)), np.cumsum(init_gaps + l, axis=1)[:, :-1]], axis=1) + pos_noise
    v = np.array(init_v, dtype=float)
    T = np.asarray(T, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    nsteps = int(round(t_end / dt))
    every = int(round(1.0 / dt))
    K = nsteps // every
    spread = np.zeros((R, K), np.float32)
    vmax = np.zeros((R, K), np.float32)
    vmin = np.zeros((R, K), np.float32)
    std = np.zeros((R, K), np.float32)
    min_gap = np.full(R, np.inf)
    a_coef, c_coef, s0 = p.a, 1.0 / (2.0 * math.sqrt(p.a * p.b)), p.s0
    sq = math.sqrt(dt)
    ids = np.arange(R) if ring_ids is None else np.asarray(ring_ids)
    block = max(1, min(2000, int(2_000_000 // max(1, R * N))))
    noise = None
    if acc is not None and acc.cols:
        cols = np.array(acc.cols, dtype=int)
        delay = int(round(acc.tau / dt))
        hist = [None] * (delay + 1)
    else:
        cols = None
    snaps_t, snaps_v, snaps_x = [], [], []
    snap_n = int(round(snapshot_every / dt)) if snapshot_every else 0
    coarse_n = int(round(coarse_every / dt)) if coarse_every else 0
    coarse_v = []
    rows = None if snapshot_rows is None else np.asarray(snapshot_rows)
    for step in range(1, nsteps + 1):
        lead_x = np.concatenate((x[:, 1:], x[:, :1]), axis=1)
        gap = np.mod(lead_x - x, L) - l
        lead_v = np.concatenate((v[:, 1:], v[:, :1]), axis=1)
        dv = v - lead_v
        sstar = np.maximum(s0 + v * T + v * dv * c_coef, s0)
        r = v / v0
        ratio = sstar / gap
        a = a_coef * (1.0 - (r * r) * (r * r) - ratio * ratio)
        if cols is not None:
            cur = (gap[:, cols].copy(), v[:, cols].copy(), lead_v[:, cols].copy())
            hist[step % (delay + 1)] = cur
            old = hist[(step - delay) % (delay + 1)] or cur
            a[:, cols] = sst_acc.acceleration(old, cur, acc.h)
        v_new = v + a * dt
        if sigma_a > 0.0:
            k = (step - 1) % block
            if k == 0:
                noise = velocity_noise(noise_seed, ids, step - 1, min(block, nsteps - step + 1), N)
            v_new = v_new + (sigma_a * sq) * noise[k]
        v_new = np.maximum(v_new, 0.0)
        x = x + 0.5 * (v + v_new) * dt
        v = v_new
        if step % every == 0:
            kk = step // every - 1
            mx, mn = v.max(axis=1), v.min(axis=1)
            vmax[:, kk], vmin[:, kk], spread[:, kk] = mx, mn, mx - mn
            std[:, kk] = v.std(axis=1)
            g_now = np.mod(np.concatenate((x[:, 1:], x[:, :1]), axis=1) - x, L) - l
            np.minimum(min_gap, g_now.min(axis=1), out=min_gap)
        if coarse_n and step % coarse_n == 0:
            coarse_v.append(v.astype(np.float32))
        if snap_n and step % snap_n == 0 and step * dt > snapshot_from:
            sel = slice(None) if rows is None else rows
            snaps_t.append(step * dt)
            snaps_v.append(v[sel].copy())
            snaps_x.append(x[sel].copy())
    out = {"spread": spread, "vmax": vmax, "vmin": vmin, "std": std, "min_gap": min_gap, "x": x, "v": v, "L": L[:, 0], "dt": dt}
    if snap_n:
        out.update(snap_t=np.array(snaps_t), snap_v=np.array(snaps_v), snap_x=np.array(snaps_x))
    if coarse_n:
        out["coarse_v"] = np.array(coarse_v)          # Zeit × Ringe × N, alle coarse_every Sekunden ab t = coarse_every
    return out


def window_range(vmax: np.ndarray, vmin: np.ndarray, t: float, window: float = WINDOW_S) -> np.ndarray:
    """Spanne max − min der Geschwindigkeit über alle Fahrzeuge im Fenster [t − window, t] (Sekundenreihen)."""
    k1, k0 = int(t), int(t - window)
    return vmax[:, k0:k1].max(axis=1) - vmin[:, k0:k1].min(axis=1)


def onset_times(spread: np.ndarray, threshold: float = WAVE_THRESHOLD) -> np.ndarray:
    """Erste Sekunde, in der die Momentaufnahme-Spanne `threshold` überschreitet (NaN, wenn nie)."""
    hit = spread > threshold
    first = hit.argmax(axis=1).astype(float) + 1.0
    first[~hit.any(axis=1)] = np.nan
    return first


def fit_rate_std_window(std: np.ndarray, lo: float = 0.05, hi: float = 2.0, skip: int = 30) -> float:
    """Wachstumsrate je s: Steigung von ln(Std) über die erste zusammenhängende Strecke, in der Std zwischen lo und hi liegt (Fenster Std 0,05 bis 2 m/s); NaN bei weniger als 10 Punkten."""
    idx = np.where((std > lo) & (std < hi))[0]
    idx = idx[idx > skip]
    if len(idx) == 0:
        return float("nan")
    breaks = np.where(np.diff(idx) > 1)[0]
    if len(breaks):
        idx = idx[: breaks[0] + 1]
    if len(idx) < 10:
        return float("nan")
    return float(np.polyfit(idx, np.log(std[idx].astype(float)), 1)[0])


def fit_rate_time_window(std: np.ndarray, t0: int = 1800, t1: int = 7200, max_std: float = 1.0) -> float:
    """Steigung von ln(Std) über das feste Zeitfenster [t0, t1) in s (nahe der Grenze); NaN, wenn Std im Fenster über max_std steigt (dann ist es nicht mehr linear)."""
    seg = std[t0:t1].astype(float)
    if len(seg) < 10 or seg.max() > max_std or seg.min() <= 0:
        return float("nan")
    return float(np.polyfit(np.arange(t0, t0 + len(seg)), np.log(seg), 1)[0])


def share_with_wave(ranges: np.ndarray, threshold: float = WAVE_THRESHOLD) -> tuple[float, float]:
    """Anteil der Läufe mit Fensterspanne > threshold und Standardfehler √(p (1 − p)/n)."""
    share = float((ranges > threshold).mean())
    return share, math.sqrt(share * (1.0 - share) / len(ranges))


def quartiles(values: np.ndarray) -> tuple[float, float, float, int]:
    """(Q1, Median, Q3, Anzahl) der endlichen Werte; NaN-Zahlen werden nicht mitgezählt (Läufe ohne Einsatz)."""
    ok = np.asarray(values, dtype=float)
    ok = ok[~np.isnan(ok)]
    if len(ok) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    return float(np.percentile(ok, 25)), float(np.median(ok)), float(np.percentile(ok, 75)), int(len(ok))


def run_homogeneous(gaps, N: int, t_end: float, seeds_pos: int, repeats: int, dt: float = 0.1, p: IdmParams = TABLE_I,
                    sigma_a: float = 0.0, noise_seed: int = 0, T=None, acc: AccConfig | None = None, **snap):
    """Bequemer Aufruf: je Lücke in `gaps` `repeats` Ringe mit denselben Anfangsstörungen (gepaart über die Lücken), Zeilen = Lücke-major."""
    gaps = np.asarray(gaps, dtype=float)
    G = len(gaps)
    g_rows = np.repeat(gaps, repeats)
    Tm = None if T is None else np.full((len(g_rows), N), T)
    init_g, init_v, Tarr, v0arr = homogeneous_start(g_rows, N, p, Tm)
    noise = np.tile(initial_disturbance(seeds_pos, repeats, N), (G, 1))
    ids = np.tile(np.arange(repeats), G)
    return simulate(init_g, init_v, Tarr, v0arr, noise, t_end, dt, p, sigma_a, noise_seed, ids, acc, **snap)
