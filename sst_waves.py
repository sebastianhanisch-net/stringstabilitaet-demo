"""Geschwindigkeit der Stau-Welle auf dem Ring, gemessen auf drei Wegen (alles aus Aufzeichnungen der Simulation, keine Formel des Modells):

* **A Kreuzkorrelation:** Fahrzeug i erlebt das Geschwindigkeitsmuster um τ später als Fahrzeug i + k; c = v_mittel − k · Abstand/τ.
* **B Front-Verfolgung:** Zeit und Ort, an denen ein Fahrzeug aufwärts durch die mittlere Geschwindigkeit fährt; Front-Geschwindigkeit = Ortsdifferenz/Zeitdifferenz zwischen Fahrzeug i und seinem Folger.
* **C Rankine-Hugoniot aus gemessenen Zuständen:** Front zwischen dem Zustand der langsamsten und dem der schnellsten Fahrzeuge (Dichte ρ, Fluss Q): c = (Q_aus − Q_Stau)/(ρ_aus − ρ_Stau).
Negative Werte heißen: die Welle läuft entgegen der Fahrtrichtung (Rückwärts im Sinn der Fahrzeugfolge)."""

from __future__ import annotations

import numpy as np


def crosscorr_speed(rec: np.ndarray, spacing: float, k: int, rec_dt: float) -> tuple[float, float]:
    """Verfahren A. rec: Geschwindigkeiten (Zeit × Fahrzeug), spacing: mittlerer Abstand Vorderkante zu Vorderkante in m. Rückgabe (c in m/s, Korrelation am Maximum)."""
    X = rec - rec.mean(axis=0, keepdims=True)
    Y = np.roll(X, -k, axis=1)
    n = len(X)
    lags = list(range(-60, 121))
    cs = []
    for lag in lags:
        a, b = (X[lag:], Y[: n - lag]) if lag >= 0 else (X[: n + lag], Y[-lag:])
        den = np.sqrt((a * a).sum() * (b * b).sum())
        cs.append((a * b).sum() / den if den > 0 else 0.0)
    cs = np.array(cs)
    j = int(np.argmax(cs))
    offset = 0.0
    if 0 < j < len(cs) - 1:
        y0, y1, y2 = cs[j - 1], cs[j], cs[j + 1]
        d = y0 - 2 * y1 + y2
        offset = 0.5 * (y0 - y2) / d if d != 0 else 0.0
    tau = (lags[j] + offset) * rec_dt
    c = rec.mean() - k * spacing / tau if tau != 0 else float("nan")
    return float(c), float(cs[j])


def front_speed(rec: np.ndarray, recx: np.ndarray, theta: float, rec_dt: float) -> tuple[float, float, int]:
    """Verfahren B. Rückgabe (Median in m/s, Quartilsabstand, Zahl der Paare); NaN, wenn keine Front gefunden wird."""
    n_t, N = rec.shape
    ev_t, ev_x = [], []
    for i in range(N):
        v = rec[:, i]
        up = np.where((v[:-1] < theta) & (v[1:] >= theta))[0]
        f = (theta - v[up]) / (v[up + 1] - v[up])
        ev_t.append((up + f) * rec_dt)
        ev_x.append(recx[up, i] + f * (recx[up + 1, i] - recx[up, i]))
    speeds = []
    for i in range(1, N):
        t_i, x_i = ev_t[i], ev_x[i]
        t_f, x_f = ev_t[i - 1], ev_x[i - 1]
        for t, x in zip(t_i, x_i):
            j = np.searchsorted(t_f, t, side="right")
            if j < len(t_f) and 0 < t_f[j] - t < 60.0:
                speeds.append((x_f[j] - x) / (t_f[j] - t))
    if not speeds:
        return float("nan"), float("nan"), 0
    s = np.array(speeds)
    return float(np.median(s)), float(np.percentile(s, 75) - np.percentile(s, 25)), int(len(s))


def rankine_hugoniot(rec: np.ndarray, recx: np.ndarray, ring_length: float, vehicle_length: float, fraction: float = 0.2) -> dict:
    """Verfahren C. Je Momentaufnahme zählen die langsamsten (Geschwindigkeit ≤ min + fraction·Spanne) zum Stau-Zustand und die schnellsten zum Ausfluss-Zustand;
    Dichte ρ = 1000/(Lücke + l) in Fz/km, Fluss Q = ρ v in Fz/h, Mediane über alle Momentaufnahmen. Rückgabe: Zustände und c in km/h."""
    lead_x = np.concatenate((recx[:, 1:], recx[:, :1]), axis=1)
    gap = np.mod(lead_x - recx, ring_length) - vehicle_length
    vmin = rec.min(axis=1, keepdims=True)
    vmax = rec.max(axis=1, keepdims=True)
    slow = rec <= vmin + fraction * (vmax - vmin)
    fast = rec >= vmax - fraction * (vmax - vmin)

    def state(mask):
        v = float(np.median(rec[mask]))
        g = float(np.median(gap[mask]))
        rho = 1000.0 / (g + vehicle_length)
        return {"v": v, "gap": g, "rho": rho, "Q": rho * v * 3.6}

    jam, out = state(slow), state(fast)
    d_rho = out["rho"] - jam["rho"]
    c = (out["Q"] - jam["Q"]) / d_rho if abs(d_rho) > 1e-9 else float("nan")
    return {"jam": jam, "out": out, "c_kmh": float(c)}


def wave_speeds(rec: np.ndarray, recx: np.ndarray, ring_length: float, vehicle_length: float, rec_dt: float) -> dict:
    """Alle drei Verfahren auf einer Aufzeichnung; Ergebnisse in km/h (negativ: entgegen der Fahrtrichtung)."""
    N = rec.shape[1]
    spacing = ring_length / N
    a1, corr1 = crosscorr_speed(rec, spacing, 1, rec_dt)
    a4, _ = crosscorr_speed(rec, spacing, 4, rec_dt)
    b, iqr, pairs = front_speed(rec, recx, float(rec.mean()), rec_dt)
    c = rankine_hugoniot(rec, recx, ring_length, vehicle_length)
    return {
        "A1_kmh": a1 * 3.6, "A4_kmh": a4 * 3.6, "corr": corr1, "B_kmh": b * 3.6, "B_iqr_kmh": iqr * 3.6, "B_pairs": pairs,
        "C_kmh": c["c_kmh"], "jam": c["jam"], "out": c["out"],
        "v_mean": float(rec.mean()), "v_min": float(rec.min()), "v_max": float(rec.max()),
    }
