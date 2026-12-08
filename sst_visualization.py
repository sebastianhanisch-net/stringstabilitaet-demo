"""Plotly-Abbildungen (alle Achsen gesperrt: Touch-Scrollen bleibt an der Seite hängen sonst am Diagramm)."""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go

import sst_constants as C
import sst_tables as TB

MARGIN = dict(l=60, r=20, t=40, b=50)


def _lock(fig: go.Figure, height: int = 380, **layout) -> go.Figure:
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=height, margin=MARGIN, legend=dict(orientation="h", y=-0.22), **layout)
    return fig


def _vline(fig: go.Figure, x: float, text: str, color: str, y: float = 1.0, dash: str = "dash"):
    fig.add_vline(x=x, line=dict(color=color, dash=dash, width=1.5))
    fig.add_annotation(x=x, y=y, yref="paper", text=text, showarrow=False, yanchor="bottom", font=dict(color=color, size=11), bgcolor="rgba(255,255,255,0.8)")


def fig_spacetime(coarse_v: np.ndarray, horizon: float) -> go.Figure:
    """Geschwindigkeit je Fahrzeug über der Zeit (Fahrzeug i folgt i + 1): Stau-Wellen laufen als schräge Streifen."""
    v = np.asarray(coarse_v)[:, 0, :] * 3.6          # Zeit × Fahrzeug, km/h
    t = np.linspace(horizon / len(v), horizon, len(v))
    fig = go.Figure(go.Heatmap(z=np.round(v.T, 1), x=np.round(t, 1), y=np.arange(1, v.shape[1] + 1), colorscale="RdYlGn", colorbar=dict(title="km/h"),
                               hovertemplate="t = %{x} s<br>Fahrzeug %{y}<br>%{z} km/h<extra></extra>"))
    fig.update_xaxes(title="Zeit [s]")
    fig.update_yaxes(title="Fahrzeug (Platz im Ring)")
    return _lock(fig, 360)


def fig_std(std: np.ndarray, rate: float, measured: float) -> go.Figure:
    """Standardabweichung der Geschwindigkeiten über der Zeit (logarithmisch) mit der Geraden des Eigenwerts."""
    t = np.arange(1, len(std) + 1)
    s = np.maximum(np.asarray(std, dtype=float), 1e-9)
    fig = go.Figure(go.Scatter(x=t[::max(1, len(t) // 900)], y=s[::max(1, len(t) // 900)], mode="lines", name="Std der Geschwindigkeit (Simulation)", line=dict(color=C.COLOR_STD)))
    if rate > 0:
        t0 = int(min(60, len(t) - 1))
        fig.add_trace(go.Scatter(x=t[t0:], y=s[t0] * np.exp(rate * (t[t0:] - t[t0])), mode="lines", name=f"Eigenwert-Gerade, Rate {rate:.5f} je s".replace(".", ","),
                                 line=dict(color=C.COLOR_THEORY, dash="dash")))
    fig.update_xaxes(title="Zeit [s]")
    fig.update_yaxes(title="Std der Geschwindigkeit [m/s]", type="log", range=[-5, 1.6])
    return _lock(fig, 340)


def fig_grenze(rows: list[dict], ring_crit: float, string_crit: float) -> go.Figure:
    """Anteil der Läufe mit Stau-Welle über der Nettolücke, je Horizont, mit Ring- und Strang-Grenze."""
    fig = go.Figure()
    for t in (1800, 3600, 7200, 10800):
        fig.add_trace(go.Scatter(x=[r["gap"] for r in rows], y=[TB.share(r, t) for r in rows], mode="lines+markers", name=f"nach {t} s".replace("1800", "1800"),
                                 line=dict(color=C.HORIZON_COLORS[t]), marker=dict(size=6)))
    _vline(fig, ring_crit, f"Ring N = 40: {ring_crit:.2f} m".replace(".", ","), C.COLOR_RING)
    _vline(fig, string_crit, f"Strang: {string_crit:.2f} m".replace(".", ","), C.COLOR_STRING, y=0.88)
    fig.update_xaxes(title="Nettolücke [m]")
    fig.update_yaxes(title="Anteil der 24 Läufe mit Stau-Welle", range=[-0.03, 1.05])
    return _lock(fig, 400)


def fig_rates(rows: list[dict], rate_of) -> go.Figure:
    """Gemessene Raten gegen den Eigenwert des Rings (je Lücke), beide Fenster."""
    gaps = [r["gap"] for r in rows if r["gap"] <= 44.0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=gaps, y=[rate_of(g) for g in gaps], mode="lines", name="Eigenwert (Ring N = 40)", line=dict(color=C.COLOR_THEORY)))
    for key, name, color in (("rate_std_window", "gemessen, Fenster Std 0,05 bis 2 m/s", C.COLOR_STD), ("rate_time_window", "gemessen, Fenster 1800 bis 7200 s", "#f58518")):
        pts = [(r["gap"], r[key]) for r in rows if r["gap"] <= 44.0 and r[key] is not None]
        fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="markers", name=name, marker=dict(color=color, size=7)))
    fig.add_hline(y=0, line=dict(color="gray", width=1))
    fig.update_xaxes(title="Nettolücke [m]")
    fig.update_yaxes(title="Wachstumsrate [1/s]")
    return _lock(fig, 360)


def fig_onset(rows: list[dict], x_key: str, x_title: str, series_key: str, series_label) -> go.Figure:
    """Einsatzzeit (Median, Quartile) der Läufe mit Einsatz, je Reihe (z. B. je σ_a) über x_key; Zellen ohne Einsatz fehlen."""
    fig = go.Figure()
    for sv in sorted({r[series_key] for r in rows}):
        pts = [r for r in rows if r[series_key] == sv and r["onset_median"] is not None]
        fig.add_trace(go.Scatter(
            x=[r[x_key] for r in pts], y=[r["onset_median"] for r in pts], mode="lines+markers", name=series_label(sv),
            error_y=dict(type="data", symmetric=False, array=[r["onset_q3"] - r["onset_median"] for r in pts], arrayminus=[r["onset_median"] - r["onset_q1"] for r in pts]),
        ))
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title="Einsatzzeit [s] (Median, Quartile)", type="log")
    return _lock(fig, 360)


def fig_gain(curves: list[tuple[str, np.ndarray, np.ndarray, str]]) -> go.Figure:
    """|G(iω)| über ω (logarithmisch); die Marke 1 trennt stringstabil (alles ≤ 1) von stringinstabil."""
    fig = go.Figure()
    for name, w, g, color in curves:
        fig.add_trace(go.Scatter(x=w, y=g, mode="lines", name=name, line=dict(color=color)))
    fig.add_hline(y=1.0, line=dict(color="gray", dash="dash", width=1))
    fig.update_xaxes(title="Kreisfrequenz ω [1/s]", type="log")
    fig.update_yaxes(title="|G(iω)| Folger/Vordermann")
    return _lock(fig, 340)


def fig_t_dependence(Ts, series: list[tuple[str, list[float], str]], y_title: str) -> go.Figure:
    fig = go.Figure()
    for name, ys, color in series:
        fig.add_trace(go.Scatter(x=list(Ts), y=ys, mode="lines+markers", name=name, line=dict(color=color)))
    fig.add_hline(y=0, line=dict(color="gray", width=1))
    fig.update_xaxes(title="Zeitlücke T [s]")
    fig.update_yaxes(title=y_title)
    return _lock(fig, 340)


def fig_waves(rows: list[dict], jam_branch: float) -> go.Figure:
    """Gemessene Wellengeschwindigkeit je Lücke und Ringgröße (zwei Messwege) gegen den Staudichte-Ast."""
    fig = go.Figure()
    for N, dash in ((40, "solid"), (100, "dot")):
        pts = [r for r in rows if r["N"] == N]
        fig.add_trace(go.Scatter(x=[r["gap"] for r in pts], y=[r["B_kmh"] for r in pts], mode="lines+markers", name=f"Front-Verfolgung, N = {N}", line=dict(dash=dash, color=C.COLOR_STD)))
        fig.add_trace(go.Scatter(x=[r["gap"] for r in pts], y=[r["A1_kmh"] for r in pts], mode="lines+markers", name=f"Kreuzkorrelation, N = {N}", line=dict(dash=dash, color="#f58518")))
    fig.add_hline(y=jam_branch, line=dict(color=C.COLOR_THEORY, dash="dash"), annotation_text=f"Staudichte-Ast {jam_branch:.2f} km/h".replace(".", ","))
    fig.update_xaxes(title="Nettolücke [m]")
    fig.update_yaxes(title="Wellengeschwindigkeit [km/h]")
    return _lock(fig, 360)
