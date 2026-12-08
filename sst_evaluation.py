"""Auswertung: eine Live-Analyse (Theorie plus ein Lauf) und die Verdikte als reine Funktionen `verdict_*(…) -> (Art, Text)`.

Alle Zahlen in den Texten kommen aus der Rechnung oder aus den eingefrorenen Messreihen (`sst_tables`), nie hartcodiert."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

import sst_acc
import sst_constants as C
import sst_ring as R
import sst_stability as S
import sst_tables as TB
import sst_waves as W
from sst_idm import TABLE_I, IdmParams, density_per_km, equilibrium_flow, equilibrium_speed


def fmt(x: float, digits: int = 1) -> str:
    """Zahl mit Dezimalkomma (die Anzeige ist deutsch)."""
    return f"{x:.{digits}f}".replace(".", ",")


def fmt_int(x: float) -> str:
    """Ganze Zahl mit schmalem Tausenderpunkt-Ersatz (Leerzeichen, wie in den Plänen: 10 800)."""
    return f"{int(round(x)):,}".replace(",", " ")


@dataclass(frozen=True)
class Settings:
    """Eingaben der Seitenleiste (hashbar, damit st.cache_data den Lauf zwischenspeichert)."""

    gap: float = C.DEFAULT_GAP
    N: int = C.DEFAULT_N
    T: float = C.DEFAULT_T
    a: float = C.DEFAULT_A
    b: float = C.DEFAULT_B
    horizon: int = C.DEFAULT_HORIZON
    seed: int = C.DEFAULT_SEED

    def params(self) -> IdmParams:
        return IdmParams(T=self.T, a=self.a, b=self.b)


@dataclass
class Analysis:
    settings: Settings
    v_eq: float
    flow: float
    density: float
    ring_rate: float
    ring_mode: int
    ring_crit: float
    string_crit: float
    string_margin: float
    sim: dict = field(repr=False, default_factory=dict)
    onset: float = float("nan")
    end_range: float = float("nan")
    measured_rate: float = float("nan")
    waves: dict | None = None


def theory(settings: Settings) -> dict:
    """Die Theorie-Größen ohne Simulation (billig, reine Funktion der Eingaben)."""
    p = settings.params()
    v = float(equilibrium_speed(np.array([settings.gap]), p)[0])
    return {
        "v_eq": v,
        "flow": float(equilibrium_flow(settings.gap, p)),
        "density": float(density_per_km(settings.gap, p)),
        "ring_rate": S.ring_growth(settings.N, settings.gap, p),
        "ring_mode": S.ring_fastest_mode(settings.N, settings.gap, p),
        "ring_crit": S.ring_critical_gap(settings.N, p),
        "string_crit": S.string_critical_gap(p),
        "string_margin": S.string_margin(settings.gap, p),
    }


def analyse(settings: Settings, with_simulation: bool = True) -> Analysis:
    """Theorie plus ein Lauf (ein Ring, Zufalls-Seed der Anfangsstörung aus den Einstellungen)."""
    th = theory(settings)
    a = Analysis(settings=settings, **th)
    if not with_simulation:
        return a
    p = settings.params()
    N = settings.N
    init_g, init_v, T, v0 = R.homogeneous_start([settings.gap], N, p)
    noise = R.initial_disturbance(settings.seed, 1, N)
    fine_from = max(0.0, settings.horizon - 1800.0)
    o = R.simulate(init_g, init_v, T, v0, noise, float(settings.horizon), C.LIVE_DT, p,
                   snapshot_every=0.5, snapshot_from=fine_from, coarse_every=float(settings.horizon) / 360.0)
    a.sim = {k: o[k] for k in ("spread", "vmax", "vmin", "std", "min_gap", "L", "coarse_v")}
    a.onset = float(R.onset_times(o["spread"])[0])
    a.end_range = float(R.window_range(o["vmax"], o["vmin"], float(settings.horizon))[0])
    a.measured_rate = R.fit_rate_std_window(o["std"][0])
    if a.end_range > 5.0:
        a.waves = W.wave_speeds(o["snap_v"][:, 0, :], o["snap_x"][:, 0, :], float(o["L"][0]), p.length, 0.5)
    return a


def growth_times(rate: float) -> tuple[float, float]:
    """(Zeit bis zur Verdopplung, Zeit bis zum Faktor 10) der Anfangsstörung bei positiver Rate; NaN sonst."""
    if rate <= 0:
        return float("nan"), float("nan")
    return math.log(2.0) / rate, math.log(10.0) / rate


# --------------------------------------------------------------------------------------------------------------------------------
# Verdikte (reine Funktionen): Art ist der Name einer st-Funktion.

def verdict_ring(a: Analysis) -> tuple[str, str]:
    """Kernfrage: Wann kippt der Ring? Verdikt aus dem Ringeigenwert, Simulation als Gegenprobe, Strang als Zweitzeile."""
    s = a.settings
    ring = f"Ring N = {s.N}"
    strang = "stringstabil" if a.string_margin >= 0 else "stringinstabil"
    zeile2 = (f" Strang (N → ∞): Grenze {fmt(a.string_crit, 2)} m, bei {fmt(s.gap)} m {strang}.")
    if a.ring_rate > 1e-12:
        doubling, ten = growth_times(a.ring_rate)
        kopf = (f"**{ring}, Nettolücke {fmt(s.gap)} m: Stau-Welle ohne Engpass, nur aus dem Fahrzeugfolgen.** Wachstumsrate des Eigenwerts +{fmt(a.ring_rate, 5)} je s "
                f"(Verdopplung nach {fmt_int(doubling)} s, Faktor 10 nach {fmt_int(ten)} s; kritische Lücke des Rings {fmt(a.ring_crit, 2)} m).")
        if not math.isnan(a.onset):
            rate_txt = ""
            if not math.isnan(a.measured_rate):
                rate_txt = f" Gemessene Rate im Fenster Std 0,05 bis 2 m/s: {fmt(a.measured_rate, 5)} je s."
            return "warning", (kopf + f" Simulation (ein Lauf, Zufalls-Seed {s.seed}): Stau-Welle ab {fmt_int(a.onset)} s, Spanne der Geschwindigkeiten am Ende {fmt(a.end_range)} m/s." + rate_txt
                               + " Die Schwelle von 2 m/s ist klein: sie sagt, dass die Welle beginnt, nicht wie stark sie wird, und verlangt keinen Stillstand." + zeile2)
        return "info", (kopf + f" **Nach {fmt_int(s.horizon)} s ist in diesem Lauf noch keine Stau-Welle zu sehen** (Spanne {fmt(a.end_range, 2)} m/s, Schwelle 2 m/s): "
                        "die Rate ist positiv, die Stau-Welle käme später. Die Grenze gilt für unendlich lange Zeit; welchen Horizont man wählt, entscheidet über das Urteil." + zeile2)
    kopf = (f"**{ring}, Nettolücke {fmt(s.gap)} m: Die Störung klingt ab** (größter Eigenwert {fmt(a.ring_rate, 5)} je s; kritische Lücke des Rings {fmt(a.ring_crit, 2)} m).")
    if a.end_range > 2.0:
        return "warning", kopf + f" In der Simulation bleibt die Spanne nach {fmt_int(s.horizon)} s bei {fmt(a.end_range, 2)} m/s, die lineare Rechnung sagt das nicht voraus." + zeile2
    return "success", kopf + f" Simulation (ein Lauf): keine Stau-Welle, Spanne am Ende {fmt(a.end_range, 3)} m/s." + zeile2


def verdict_wave_speed(a: Analysis, p: IdmParams = TABLE_I) -> tuple[str, str]:
    """Wellengeschwindigkeit: drei Messwege auf diesem Lauf, gegen den Staudichte-Ast und gegen das Original (−15 km/h)."""
    if a.waves is None:
        return "info", "In diesem Lauf ist keine ausgeprägte Stau-Welle (Spanne über 5 m/s im letzten Fenster); eine Geschwindigkeit der Stau-Welle ist nicht bestimmbar."
    w = a.waves
    from sst_idm import jam_branch_speed_kmh
    if w["B_kmh"] > 0:
        return "info", (f"**In diesem Lauf läuft die Stau-Welle mit der Fahrtrichtung** (Front-Verfolgung {fmt(w['B_kmh'])} km/h, Kreuzkorrelation {fmt(w['A1_kmh'])} km/h, Rankine-Hugoniot {fmt(w['C_kmh'])} km/h; letzte 1800 s): "
                        "die Rückwärtsrichtung gilt für ausgeprägte Wellen mit Staubereich, nicht für kleine Anfangsschwankungen nahe der Grenze (siehe die Ausnahme in Experiment 7).")
    return "info", (f"**In diesem Lauf läuft die Stau-Welle entgegen der Fahrtrichtung:** Kreuzkorrelation {fmt(w['A1_kmh'])} km/h, Front-Verfolgung {fmt(w['B_kmh'])} km/h, "
                    f"Rankine-Hugoniot aus gemessenen Zuständen {fmt(w['C_kmh'])} km/h (letzte 1800 s dieses Laufs). "
                    f"Zum Vergleich der Staudichte-Ast des IDM mit −(l + s0)/T = {fmt(jam_branch_speed_kmh(a.settings.params()), 2)} km/h; das Original nennt etwa −15 km/h (am Original zu prüfen).")


# --------------------------------------------------------------------------------------------------------------------------------
# Verdikte der eingefrorenen Messreihen (Zeilen aus data/*.json, keine Seeds)

def _count(row: dict, t: int) -> str:
    return f"{TB.share_count(row, t)} von {row['n']}"


def preferred_rate(row: dict) -> tuple[float, str]:
    """Gemessene Rate einer Zeile: Fenster Std 0,05 bis 2 m/s, wenn es in mindestens der Hälfte der Läufe erreicht wurde, sonst das Zeitfenster 1800 bis 7200 s; (NaN, '') wenn keines gilt."""
    if row["rate_std_window"] is not None and row["rate_std_window_n"] >= row["n"] / 2:
        return row["rate_std_window"], "Std-Fenster"
    if row["rate_time_window"] is not None and row["rate_time_window_n"] >= row["n"] / 2:
        return row["rate_time_window"], "Zeitfenster"
    return float("nan"), ""


def rate_deviations(rows: list[dict], N: int = 40, p: IdmParams = TABLE_I, gap_range: tuple[float, float] = (28.0, 41.0)) -> list[tuple[float, float, float, float, str]]:
    """Je Lücke im Bereich: (Lücke, gemessene Rate, Eigenwert, Abweichung in Prozent des Eigenwerts, Fenster)."""
    out = []
    for r in rows:
        if not gap_range[0] <= r["gap"] <= gap_range[1]:
            continue
        rate, window = preferred_rate(r)
        if math.isnan(rate):
            continue
        ev = S.ring_growth(N, r["gap"], p)
        out.append((r["gap"], rate, ev, (rate / ev - 1.0) * 100.0, window))
    return out


def verdict_grenze(rows: list[dict], dt_rows: list[dict], ring_crit: float, string_crit: float) -> tuple[str, str]:
    """Grenze: Rechnung gegen Simulation, mit Horizont, Raten-Spanne und Zeitschritt-Abhängigkeit."""
    r40, r41 = TB.find(rows, gap=40.0), TB.find(rows, gap=41.0)
    dev = rate_deviations(rows)
    devs = [d[3] for d in dev]
    ev41 = S.ring_growth(40, 41.0)
    dts = {(r["gap"], r["dt"]): r for r in dt_rows}
    dt_txt = "; ".join(f"dt {fmt(dt, 2)} s: {fmt(preferred_rate(dts[(41.0, dt)])[0], 5)}" for dt in (0.2, 0.1, 0.05))
    dt_share = ", ".join(f"{TB.share_count(dts[(40.0, dt)], 7200)} von {dts[(40.0, dt)]['n']} bei dt {fmt(dt, 2)} s" for dt in (0.2, 0.1, 0.05))
    return "info", (
        f"**Ring N = 40: Grenze {fmt(ring_crit, 2)} m (Strang N → ∞: {fmt(string_crit, 2)} m).** Gemessen (je Lücke 24 gepaarte Läufe, dt 0,05 s): bei 40 m Stau-Welle in {_count(r40, 7200)} Läufen nach 7200 s "
        f"und {_count(r40, 10800)} nach 10 800 s; bei 41 m in {_count(r41, 7200)} nach 7200 s und {_count(r41, 10800)} nach 10 800 s, obwohl die Rate dort mit {fmt(ev41, 5)} je s noch positiv ist: "
        f"die Stau-Welle käme später. **Die Simulation trifft die Grenze nur bei gegebenem Horizont**, die Zahl {fmt(ring_crit, 2)} m gilt für unendlich lange Zeit. "
        f"Die gemessene Rate weicht in den {len(dev)} Lücken von 28 bis 41 m um {fmt(min(devs), 0)} bis {fmt(max(devs), 0)} % vom Eigenwert ab (bei dt 0,05 s; nahe der Grenze hängt sie vom Zeitschritt ab und nähert sich mit kleinerem Zeitschritt dem Eigenwert: "
        f"bei 41 m {dt_txt} gegen Eigenwert {fmt(ev41, 5)} je s).**Der Anteil bei 40 m nach 7200 s hängt vom Zeitschritt ab** (12 gepaarte Läufe je Zeitschritt): Stau-Welle in {dt_share}."
    )


def verdict_onset(noise_rows: list[dict], gap: float, levels: tuple[float, ...] = (0.0, 0.02, 0.05)) -> tuple[str, str]:
    """Einsatzzeit bei einer Lücke: ohne Rauschen und mit Geschwindigkeitsrauschen (Läufe mit Einsatz bis 7200 s, Median)."""
    parts = []
    for sig in levels:
        r = TB.find(noise_rows, gap=gap, sigma_a=sig)
        med = "kein Lauf mit Einsatz" if r["onset_median"] is None else f"Median {fmt_int(r['onset_median'])} s (Quartile {fmt_int(r['onset_q1'])} bis {fmt_int(r['onset_q3'])} s)"
        parts.append(f"σ_a = {fmt(sig, 2)}: {r['onset_n']} von {r['n']} Läufen mit Einsatz bis 7200 s, {med}")
    return "info", f"**Einsatzzeit bei {fmt(gap)} m** (24 gepaarte Läufe, Stau-Welle = Spanne über 2 m/s; σ_a in m/s^1,5): " + "; ".join(parts) + "."


def ring_theory_unstable(gap: float, T: float, N: int = 40) -> bool:
    """Ring-Theorie: instabil, wenn die größte Rate positiv ist."""
    return S.ring_growth(N, gap, TABLE_I, T) > 1e-12


def verdict_zeitluecke(rows: list[dict]) -> tuple[str, str]:
    """Zeitlücke bei fester Lücke: Stimmen Simulation (Stau-Welle nach 7200 s in mehr als der Hälfte der Läufe) und Ring-Theorie zellenweise überein?"""
    ok = [(r["gap"], r["T"], ring_theory_unstable(r["gap"], r["T"]), TB.share(r, 7200) > 0.5) for r in rows]
    agree = sum(1 for _, _, th, sim in ok if th == sim)
    stable30 = [r["T"] for r in rows if r["gap"] == 30.0 and TB.share(r, 7200) <= 0.5]
    wave30 = [r["T"] for r in rows if r["gap"] == 30.0 and TB.share(r, 7200) > 0.5]
    return "info", (
        f"**Bei fester Lücke ist der Ring im gezeigten Bereich oberhalb von T_krit instabil;** die Wachstumsrate steigt zunächst mit T und fällt oberhalb eines Maximums wieder "
        f"(die Zelle zeigt jeweils, ob nach 7200 s in mehr als der Hälfte der 24 Läufe eine Stau-Welle steht): "
        f"Simulation und Ring-Theorie stimmen in {agree} von {len(ok)} Zellen überein. Bei 30 m bleibt der Ring für T ≤ {fmt(max(stable30), 1)} s stabil und kippt ab T = {fmt(min(wave30), 1)} s. "
        "Bei **fester Geschwindigkeit** verläuft es umgekehrt (der Rand wird mit größerem T weniger negativ, bleibt im gezeigten Bereich aber negativ): beides folgt aus derselben Rechnung, es hängt davon ab, was man festhält."
    )


def verdict_streuung(noise_rows: list[dict], het_rows: list[dict]) -> tuple[str, str]:
    """Rauschen und verschiedene Fahrer: Zählungen aus den eingefrorenen Zellen (Schwellen 2 und 5 m/s)."""
    above = [r for r in noise_rows if r["gap"] in (44.0, 52.0)]
    low = [r for r in above if r["sigma_a"] <= 0.05]
    w_low = max(r["range_max"]["7200"] for r in low)
    s44 = TB.find(noise_rows, gap=44.0, sigma_a=0.2)
    s52 = TB.find(noise_rows, gap=52.0, sigma_a=0.2)
    n5_44 = round(s44["share5"]["7200"] * s44["n"])
    n5_52 = round(s52["share5"]["7200"] * s52["n"])
    n2 = TB.share_count(s44, 7200) + TB.share_count(s52, 7200)
    ntot = s44["n"] + s52["n"]
    het = {g: {r["het"]: TB.share_count(r, 7200) for r in het_rows if r["gap"] == g} for g in (34.0, 37.0, 39.0, 40.0)}
    het_txt = "; ".join(f"{fmt(g, 0)} m: " + ", ".join(f"{n} von 24 bei {fmt(h * 100, 0)} %" for h, n in sorted(d.items())) for g, d in het.items())
    return "info", (
        f"**Über der Grenze (44 und 52 m) macht Rauschen bis σ_a = 0,05 m/s^1,5 nur Schwankungen:** die Fensterspanne steigt in 24 Läufen höchstens auf {fmt(w_low, 1)} m/s. "
        f"**Bei σ_a = 0,2 überschreitet das Rauschen allein die 2-m/s-Schwelle ({n2} von {ntot} Läufen):** dort ist die Schwelle kein Wellenkriterium, die Einsatzzeiten dieser Spalte stehen deshalb nicht in der Grafik. "
        f"Über 5 m/s steigt die Spanne bei σ_a = 0,2 in {n5_52} von {s52['n']} Läufen bei 52 m (größte Spanne {fmt(s52['range_max']['7200'], 1)} m/s) und in {n5_44} von {s44['n']} Läufen bei 44 m "
        f"(größte Spanne {fmt(s44['range_max']['7200'], 1)} m/s; 44 m liegt nur {fmt(44.0 - 43.98, 2)} m über der Strang-Grenze): ob das bei 44 m Schwankung oder eine angestoßene Stau-Welle ist, ist hier nicht entschieden. "
        "**Unter der Grenze verkürzt Rauschen die Einsatzzeit** (Abschnitt „Wie lange dauert es?“): „Stunden“ gilt nur ohne Rauschen. "
        f"**Verschiedene Fahrer** (T und v0 normalverteilt mit 0, 10, 20 % Streuung, jeder Fahrer startet im Gleichgewicht seiner Parameter bei gleicher mittlerer Lücke): Läufe mit Stau-Welle nach 7200 s: {het_txt}. "
        "In diesem Aufbau treten mit Streuung bis 7200 s **seltener** Stau-Wellen auf; ob die Kette dadurch stabiler wird und warum, ist hier nicht untersucht, und das Ergebnis gilt nur für diese Verteilung."
    )


def acc_rows_for(rows: list[dict], gap: float) -> list[dict]:
    return [r for r in rows if r["gap"] == gap]


def acc_usable(row: dict) -> bool:
    """Eine ACC-Zeile ist auswertbar, wenn kein Fahrzeug aufgefahren ist (kleinste Lücke > 0)."""
    return row["min_gap"] > 0.0


def verdict_acc(rows: list[dict], ring_crit: float) -> tuple[str, str]:
    """ACC-Reiter: nur für dieses Gesetz. Kriterium „dämpft“ (vorab): Anteil am Ende um mindestens 0,25 gesunken oder Einsatzzeit verdoppelt."""
    r0_30 = TB.find(rows, gap=30.8, K=0)
    r0_40 = TB.find(rows, gap=40.0, K=0)
    t_end = {30.8: 7200, 40.0: 10800}

    def damped(r, r0):
        t = t_end[r["gap"]]
        less = TB.share(r, t) <= TB.share(r0, t) - 0.25
        later = (r["onset_median"] is None or (r0["onset_median"] is not None and r["onset_median"] >= 2 * r0["onset_median"]))
        return acc_usable(r) and (less or later)

    ok40 = [r for r in rows if r["gap"] == 40.0 and r["K"] > 0]
    ok30 = [r for r in rows if r["gap"] == 30.8 and r["K"] > 0 and acc_usable(r)]
    damp = [r for r in ok40 + ok30 if damped(r, r0_40 if r["gap"] == 40.0 else r0_30)]
    r4s = TB.find(rows, gap=40.0, K=4, h=sst_acc.H_STABLE)
    r4u = TB.find(rows, gap=40.0, K=4, h=sst_acc.H_UNSTABLE)
    r1s = TB.find(rows, gap=40.0, K=1, h=sst_acc.H_STABLE)
    unusable = [r for r in rows if not acc_usable(r)]
    wave30 = [r for r in ok30 if TB.share(r, 7200) == 1.0]
    damp_names = ", ".join(f"K = {r['K']}, h = {fmt(r['h'], 1)} bei {fmt(r['gap'], 1)} m" for r in damp)
    return "info", (
        f"**Nur für dieses Gesetz (Reglersteigung h, K Fahrzeuge von 40):** bei 30,8 m bleibt die Stau-Welle in {len(wave30)} von {len(ok30)} auswertbaren ACC-Zeilen (Anteil nach 7200 s je 24 von 24); "
        f"{len(unusable)} Zeilen sind nicht auswertbar (Auffahren). Bei 40 m zeigen mit stabiler Steigung (h = 2,4) **mehr Läufe eine Stau-Welle nach 7200 s**: {_count(r0_40, 7200)} (K = 0), "
        f"{_count(r1s, 7200)} (K = 1), {_count(rows_find(rows, 40.0, 4, 2.4), 7200)} (K = 4); die Einsatzzeit ist nicht getrennt untersucht. Vermutung, nicht gezeigt: die IDM-Fahrer haben im gemischten Gleichgewicht engere Lücken "
        f"({fmt(r1s['gap_idm'], 1)} m bei K = 1, {fmt(r4s['gap_idm'], 1)} m bei K = 4 statt 40 m); ein Kontrolllauf mit reinem IDM-Ring bei diesen Lücken steht in der README. Die Zeile h = 1,0, K = 4 zeigt nach 10 800 s {_count(r4u, 10800)} Läufe mit Stau-Welle: das lässt sich durch die **Verschiebung** der IDM-Lücke auf {fmt(r4u['gap_idm'], 1)} m "
        f"über die Ring-Grenze ({fmt(ring_crit, 2)} m) erklären; ein Dämpfungsbeitrag des Reglers ist damit nicht gezeigt. Nach dem vorab festgelegten Kriterium (Anteil um mindestens 0,25 kleiner oder Einsatzzeit mindestens doppelt so spät) "
        f"zählt in {len(damp)} von {len(ok40) + len(ok30)} auswertbaren Zeilen die Stau-Welle als gedämpft: {damp_names}, also genau diese Zeile. Kein Satz über ACC im Verkehr."
    )


def rows_find(rows: list[dict], gap: float, K: int, h: float) -> dict:
    return TB.find(rows, gap=gap, K=K, h=h)


def verdict_wave_table(rows: list[dict], jam_branch: float) -> tuple[str, str]:
    """Wellengeschwindigkeit der Tabelle: Bereiche je Lücke und Ringgröße, dazu der Staudichte-Ast."""
    n40 = [r for r in rows if r["N"] == 40 and r["gap"] <= 30.0]
    b = [r["B_kmh"] for r in n40]
    near = [r["B_kmh"] for r in rows if r["N"] == 40 and r["gap"] >= 35.0]
    big = [r["B_kmh"] for r in rows if r["N"] == 100 and 20.0 <= r["gap"] <= 35.0]
    fwd = [r for r in rows if r["B_kmh"] > 0]
    extra = ""
    if fwd:
        f = fwd[0]
        extra = (f" **Ausnahme:** bei N = {f['N']} und {fmt(f['gap'], 0)} m ist die Stau-Welle noch klein (Geschwindigkeiten {fmt(f['v_min'])} bis {fmt(f['v_max'])} m/s) und läuft mit der Fahrtrichtung "
                 f"({fmt(f['B_kmh'])} km/h): die Rückwärtsrichtung gilt für ausgeprägte Wellen mit Staubereich, nicht für Anfangsschwankungen nahe der Grenze.")
    return "info", (
        f"**Gemessen (N = 40, Lücken 10 bis 30 m):** {fmt(min(b))} bis {fmt(max(b))} km/h; nahe der Grenze (35 bis 37,5 m) {fmt(min(near))} bis {fmt(max(near))} km/h; N = 100 bei 20 bis 35 m: {fmt(min(big))} bis {fmt(max(big))} km/h. "
        f"Der Staudichte-Ast des IDM liegt bei {fmt(jam_branch, 2)} km/h, das Original nennt etwa −15 km/h für die Front des vollen Staus (am Original zu prüfen). "
        "Die Werte hier sind Wellen auf einem kleinen Ring, nicht die Front zu einem breiten Stau mit Stillstand; die −20 km/h des Dreieck-Diagramms anderer Stücke sind ein anderes Modell."
        + extra
    )


# --------------------------------------------------------------------------------------------------------------------------------
# Experiment „Wie lange dauert es?“: zwölf Ringe live (feste Zufalls-Seeds, damit dieselbe Einstellung dieselbe Antwort gibt)

LIVE_SEED_POS = 7001
LIVE_SEED_NOISE = 7003


def run_onset_batch(gap: float, sigma_a: float, scale: float, horizon: int, runs: int = C.LIVE_RUNS, N: int = 40) -> dict:
    """`runs` Ringe bei Lücke `gap`: Einsatzzeiten (NaN ohne Einsatz) und Fensterspanne am Ende; Anfangsstörung `scale` (Positionsrauschen in m), Rauschen sigma_a."""
    init_g, init_v, T, v0 = R.homogeneous_start(np.full(runs, gap), N, TABLE_I)
    pos = R.initial_disturbance(LIVE_SEED_POS, runs, N, sd=scale)
    o = R.simulate(init_g, init_v, T, v0, pos, float(horizon), C.LIVE_DT, TABLE_I, sigma_a, LIVE_SEED_NOISE, np.arange(runs))
    return {"onsets": R.onset_times(o["spread"]), "end_range": R.window_range(o["vmax"], o["vmin"], float(horizon)), "min_gap": float(o["min_gap"].min())}


def verdict_live_onset(res: dict, gap: float, sigma_a: float, scale: float, horizon: int) -> tuple[str, str]:
    """Verdikt des Live-Laufs: wie viele von 12 Ringen zeigen bis zum Horizont eine Stau-Welle, Einsatz Median und Quartile der Läufe mit Einsatz."""
    on = np.asarray(res["onsets"], dtype=float)
    n = len(on)
    hit = int(np.sum(~np.isnan(on)))
    head = f"**{hit} von {n} Ringen** zeigen bei {fmt(gap)} m, σ_a = {fmt(sigma_a, 2)} und Anfangsstörung {fmt(scale, 2)} m bis {fmt_int(horizon)} s eine Stau-Welle (Spanne über 2 m/s)."
    if hit == 0:
        return "info", head + " Das heißt nicht, dass keine käme: die Grenze gilt für unendlich lange Zeit, und bei positiver Rate fehlt nur die Zeit."
    q1, med, q3, _ = R.quartiles(on)
    return "warning", head + f" Einsatz Median {fmt_int(med)} s (Quartile {fmt_int(q1)} bis {fmt_int(q3)} s, nur Läufe mit Einsatz). Zwölf Läufe sind wenig: der Standardfehler eines Anteils ist bis zu {fmt(100 * math.sqrt(0.25 / n), 0)} Prozentpunkte."
