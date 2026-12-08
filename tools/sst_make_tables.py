"""Erzeuger der eingefrorenen Messreihen (data/sst_<teil>.json) der Demo „Stau ohne Engpass“.

Aufruf (aus dem Demo-Ordner, Python des Test-venv):  python tools/sst_make_tables.py --part grenze|zeitluecke|streuung|acc|wellen [--out DIR]
                                                     python tools/sst_make_tables.py --check [--part ...]   (rechnet je Teil eine Stichprobe neu und vergleicht mit der Datei)

Die Messreihen sind teuer (Minuten bis eine Viertelstunde je Teil) und stehen darum als Dateien im Repository; die App rechnet sie nicht neu.
Vor dem Lauf festgelegte Kriterien (nicht nachträglich geändert):
* **Stau-Welle** := Spanne max − min der Geschwindigkeit über alle Fahrzeuge im 300-s-Fenster vor dem Zeitpunkt > 2 m/s. Anteil der Läufe mit Standardfehler √(p(1 − p)/n), n = 24.
* **Einsatzzeit** := erste Sekunde mit Momentaufnahme-Spanne > 2 m/s (nur Läufe mit Einsatz; die anderen zählen als „kein Einsatz bis zum Ende“).
* **Rate** := Steigung von ln(Std) je Sekunde, zwei vorab genannte Fenster: Std 0,05 bis 2 m/s (schnell wachsende Fälle) und Zeitfenster 1800 bis 7200 s (nahe der Grenze, gültig nur, wenn Std dort unter 1 m/s bleibt).
* Zeitschritt: 0,05 s im Raster der Grenze, 0,1 s sonst; 0,2 s wird nur in der dt-Reihe gezeigt.
* Zufalls-Seeds (Basis 21061210 + 100000 · 4 = 21461210, getrennt von den Seeds des Plans): Positionsrauschen 21461211, Fahrer-Streuung 21461212, Geschwindigkeitsrauschen 21461213, dt-Reihe 21461215, Zeitlücke 21461216, Wellen 21461214 + N.
Die Läufe jeder Reihe sind gepaart: dieselben 24 Anfangsstörungen für alle Lücken."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sst_acc  # noqa: E402
import sst_ring as R  # noqa: E402
import sst_waves  # noqa: E402
from sst_idm import TABLE_I  # noqa: E402

DATA = ROOT / "data"
N_RING = 40
RUNS = 24
CHECKPOINTS = (1800, 3600, 7200, 10800)
SEED_POS, SEED_HET, SEED_NOISE, SEED_DT, SEED_T = 21461211, 21461212, 21461213, 21461215, 21461216
SEED_WAVE = 21461214

GRENZE_GAPS = (28.0, 30.0, 32.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 39.5, 40.0, 40.5, 41.0, 41.25, 41.5, 42.0, 42.5, 43.0, 44.0, 45.0, 46.0, 48.0, 50.0, 55.0, 60.0)
DT_GAPS, DT_VALUES, DT_RUNS = (40.0, 41.0), (0.2, 0.1, 0.05), 12
T_GAPS, T_VALUES = (30.0, 35.0), (0.8, 1.0, 1.2, 1.4, 1.6, 2.0)
NOISE_GAPS, NOISE_LEVELS = (30.0, 34.0, 37.0, 39.0, 40.0, 44.0, 52.0), (0.0, 0.02, 0.05, 0.2)
HET_GAPS, HET_LEVELS = (34.0, 37.0, 39.0, 40.0, 42.0, 44.0), (0.0, 0.1, 0.2)
ACC_CASES = ((30.8, 7200.0), (40.0, 10800.0))
ACC_ROWS = ((0, 0.0), (1, 2.4), (4, 2.4), (1, 1.0), (4, 1.0))   # (K, h)
WAVE_CASES = ((40, (10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 37.5)), (100, (20.0, 25.0, 30.0, 35.0, 40.0)))
WAVE_T_END, WAVE_REC_DT, WAVE_REC_S = 7200.0, 0.5, 1800.0


def _clean(x):
    """JSON-fähig: NumPy-Typen in Python-Typen, NaN zu None, rekursiv; Gleitkommazahlen auf 8 Stellen."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(float(x)) else round(float(x), 8)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def dump_json(d: dict) -> str:
    """Eine Zeile je Zeile der Reihe (lesbar im Diff, kurz)."""
    parts = []
    for key, value in d.items():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            body = ",\n".join("  " + json.dumps(v, ensure_ascii=False) for v in value)
            parts.append(f' "{key}": [\n{body}\n ]')
        else:
            parts.append(f' "{key}": {json.dumps(value, ensure_ascii=False)}')
    return "{\n" + ",\n".join(parts) + "\n}\n"


def _median_valid(values) -> tuple[float, int]:
    ok = np.asarray(values, dtype=float)
    ok = ok[~np.isnan(ok)]
    return (float(np.median(ok)) if len(ok) else float("nan")), int(len(ok))


def _cell_stats(o, sl, t_end: float, checkpoints) -> dict:
    """Kennzahlen einer Zelle (Ringe sl) aus einem Lauf: Anteile mit Welle, Einsatzzeiten, Raten, größte Spanne, kleinste Lücke."""
    sp, vmax, vmin, std = o["spread"][sl], o["vmax"][sl], o["vmin"][sl], o["std"][sl]
    n = sp.shape[0]
    out: dict = {"n": n, "share": {}, "share_se": {}, "share5": {}, "range_median": {}, "range_max": {}}
    for t in checkpoints:
        if t > t_end:
            continue
        w = R.window_range(vmax, vmin, float(t))
        share, se = R.share_with_wave(w)
        out["share"][t], out["share_se"][t] = share, se
        out["share5"][t] = float((w > 5.0).mean())
        out["range_median"][t], out["range_max"][t] = float(np.median(w)), float(w.max())
    onsets = R.onset_times(sp)
    q1, med, q3, cnt = R.quartiles(onsets)
    out["onsets"] = onsets
    out["onset_q1"], out["onset_median"], out["onset_q3"], out["onset_n"] = q1, med, q3, cnt
    rs = [R.fit_rate_std_window(std[i]) for i in range(n)]
    rt = [R.fit_rate_time_window(std[i]) for i in range(n)] if t_end >= 7200 else [float("nan")] * n
    out["rate_std_window"], out["rate_std_window_n"] = _median_valid(rs)
    out["rate_time_window"], out["rate_time_window_n"] = _median_valid(rt)
    out["min_gap"] = float(o["min_gap"][sl].min())
    return out


def part_grenze(gaps=GRENZE_GAPS, dt: float = 0.05, t_end: float = 10800.0, chunk: int = 5) -> dict:
    rows = []
    for i in range(0, len(gaps), chunk):
        g = gaps[i : i + chunk]
        o = R.run_homogeneous(g, N_RING, t_end, SEED_POS, RUNS, dt=dt)
        for j, gap in enumerate(g):
            row = {"gap": gap}
            row.update(_cell_stats(o, slice(j * RUNS, (j + 1) * RUNS), t_end, CHECKPOINTS))
            rows.append(row)
    return {"rows": rows}


def part_dt(dt_values=DT_VALUES, gaps=DT_GAPS, t_end: float = 10800.0) -> list[dict]:
    rows = []
    for dt in dt_values:
        o = R.run_homogeneous(gaps, N_RING, t_end, SEED_DT, DT_RUNS, dt=dt)
        for j, gap in enumerate(gaps):
            row = {"gap": gap, "dt": dt}
            row.update(_cell_stats(o, slice(j * DT_RUNS, (j + 1) * DT_RUNS), t_end, (7200, 10800)))
            rows.append(row)
    return rows


def part_zeitluecke(gaps=T_GAPS, values=T_VALUES, t_end: float = 7200.0) -> dict:
    rows = []
    for gap in gaps:
        g_rows = np.repeat(gap, len(values) * RUNS)
        T = np.repeat(np.array(values), RUNS)[:, None] * np.ones((1, N_RING))
        init_g, init_v, Tarr, v0arr = R.homogeneous_start(g_rows, N_RING, TABLE_I, T)
        noise = np.tile(R.initial_disturbance(SEED_T, RUNS, N_RING), (len(values), 1))
        o = R.simulate(init_g, init_v, Tarr, v0arr, noise, t_end, 0.1)
        for j, T_val in enumerate(values):
            row = {"gap": gap, "T": T_val}
            row.update(_cell_stats(o, slice(j * RUNS, (j + 1) * RUNS), t_end, (3600, 7200)))
            rows.append(row)
    return {"rows": rows}


def part_streuung(t_end: float = 7200.0, noise_gaps=NOISE_GAPS, noise_levels=NOISE_LEVELS, het_gaps=HET_GAPS, het_levels=HET_LEVELS) -> dict:
    noise_rows = []
    for sig in noise_levels:
        o = R.run_homogeneous(noise_gaps, N_RING, t_end, SEED_POS, RUNS, dt=0.1, sigma_a=sig, noise_seed=SEED_NOISE)
        for j, gap in enumerate(noise_gaps):
            row = {"gap": gap, "sigma_a": sig}
            row.update(_cell_stats(o, slice(j * RUNS, (j + 1) * RUNS), t_end, (3600, 7200)))
            noise_rows.append(row)
    het_rows = []
    for rel in het_levels:
        T, v0 = R.heterogeneous_draws(SEED_HET, RUNS, N_RING, rel)
        G = len(het_gaps)
        g_rows = np.repeat(het_gaps, RUNS)
        init_g, init_v, Tarr, v0arr = R.homogeneous_start(g_rows, N_RING, TABLE_I, np.tile(T, (G, 1)), np.tile(v0, (G, 1)))
        noise = np.tile(R.initial_disturbance(SEED_POS, RUNS, N_RING), (G, 1))
        o = R.simulate(init_g, init_v, Tarr, v0arr, noise, t_end, 0.1)
        for j, gap in enumerate(het_gaps):
            row = {"gap": gap, "het": rel}
            row.update(_cell_stats(o, slice(j * RUNS, (j + 1) * RUNS), t_end, (3600, 7200)))
            het_rows.append(row)
    return {"noise_rows": noise_rows, "het_rows": het_rows}


def acc_row(gap: float, K: int, h: float, t_end: float) -> dict:
    init_g, init_v, T, v0 = R.acc_start(gap, N_RING, K, h, RUNS)
    noise = R.initial_disturbance(SEED_POS, RUNS, N_RING)
    cfg = R.AccConfig(sst_acc.acc_columns(N_RING, K), h) if K else None
    o = R.simulate(init_g, init_v, T, v0, noise, t_end, 0.1, acc=cfg)
    mixed = sst_acc.mixed_gaps(gap, N_RING, K, h)
    row = {"gap": gap, "K": K, "h": h, "v_star": mixed["v"], "gap_idm": mixed["gap_idm"], "gap_acc": mixed["gap_acc"] if K else None,
           "headway_acc": mixed["headway_acc"] if K else None}
    row.update(_cell_stats(o, slice(0, RUNS), t_end, (3600, 7200, 10800)))
    return row


def part_acc() -> dict:
    return {"rows": [acc_row(gap, K, h, t_end) for gap, t_end in ACC_CASES for K, h in ACC_ROWS], "cases": [[g, t] for g, t in ACC_CASES]}


def part_wellen() -> dict:
    rows = []
    for N, gaps in WAVE_CASES:
        o = R.run_homogeneous(gaps, N, WAVE_T_END, SEED_WAVE + N, 1, dt=0.1, snapshot_every=WAVE_REC_DT, snapshot_from=WAVE_T_END - WAVE_REC_S)
        for j, gap in enumerate(gaps):
            res = sst_waves.wave_speeds(o["snap_v"][:, j, :], o["snap_x"][:, j, :], float(o["L"][j]), TABLE_I.length, WAVE_REC_DT)
            rows.append({"N": N, "gap": gap, **res})
    return {"rows": rows, "t_end": WAVE_T_END, "rec_s": WAVE_REC_S}


def build(part: str) -> dict:
    if part == "grenze":
        d = part_grenze()
        d["dt_rows"] = part_dt()
    elif part == "zeitluecke":
        d = part_zeitluecke()
    elif part == "streuung":
        d = part_streuung()
    elif part == "acc":
        d = part_acc()
    elif part == "wellen":
        d = part_wellen()
    else:
        raise SystemExit(f"unbekannter Teil: {part}")
    d["meta"] = {"part": part, "runs": RUNS, "ring_vehicles": N_RING, "idm": "Tabelle I", "generator": "tools/sst_make_tables.py", "seeds": {
        "position": SEED_POS, "driver_spread": SEED_HET, "velocity_noise": SEED_NOISE, "dt_series": SEED_DT, "time_gap": SEED_T, "waves": SEED_WAVE}}
    return d


# --------------------------------------------------------------------------------------------------------------------------------
# Stichproben für --check: je Teil wenige Zellen, die mit derselben Rechnung neu bestimmt und mit der Datei verglichen werden.

def sample_cells(part: str) -> list[dict]:
    """Neu gerechnete Zellen (gleiche Form wie die Zeilen der Datei) für die Stichprobe."""
    if part == "grenze":
        return part_grenze(gaps=(37.0, 41.0), chunk=2)["rows"]
    if part == "zeitluecke":
        return part_zeitluecke(gaps=(30.0,), values=(1.0, 1.2))["rows"]
    if part == "streuung":
        d = part_streuung(noise_gaps=(37.0,), noise_levels=(0.05,), het_gaps=(39.0,), het_levels=(0.1,))
        return d["noise_rows"] + d["het_rows"]
    if part == "acc":
        return [acc_row(30.8, 1, 2.4, 7200.0)]
    if part == "wellen":
        o = R.run_homogeneous((30.0,), 40, WAVE_T_END, SEED_WAVE + 40, 1, dt=0.1, snapshot_every=WAVE_REC_DT, snapshot_from=WAVE_T_END - WAVE_REC_S)
        res = sst_waves.wave_speeds(o["snap_v"][:, 0, :], o["snap_x"][:, 0, :], float(o["L"][0]), TABLE_I.length, WAVE_REC_DT)
        return [{"N": 40, "gap": 30.0, **res}]
    raise SystemExit(f"unbekannter Teil: {part}")


def _same_cell(a: dict, b: dict) -> bool:
    """Gleiche Zelle? (Lücke, Zeitlücke, σ_a, Streuung, K, h, N)."""
    keys = ("gap", "T", "sigma_a", "het", "K", "h", "N")
    return all(a.get(k) == b.get(k) for k in keys if k in a or k in b)


def compare_cell(fresh: dict, stored: dict, rel: float = 0.02) -> list[str]:
    """Abweichungen zwischen neu gerechneter und gespeicherter Zelle: Anteile um höchstens einen Lauf, Raten und Zeiten relativ innerhalb `rel`."""
    problems = []
    fresh, stored = _clean(fresh), _clean(stored)
    for key, value in fresh.items():
        s = stored.get(key)
        if key in ("share", "share5"):
            for t, v in value.items():
                if abs(v - s[t]) > 1.0 / fresh["n"] + 1e-9:
                    problems.append(f"{key}[{t}]: neu {v} gegen Datei {s[t]}")
        elif key in ("onsets", "share_se", "range_median", "range_max", "jam", "out", "onset_q1", "onset_q3", "rate_std_window_n", "rate_time_window_n"):
            continue
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and key not in ("gap", "T", "sigma_a", "het", "K", "h", "N", "n"):
            if s is None or abs(value - s) > rel * max(abs(s), 1e-6) + 1e-9:
                problems.append(f"{key}: neu {value} gegen Datei {s}")
    return problems


def check(part: str, path: Path | None = None) -> list[str]:
    path = path or DATA / f"sst_{part}.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    pool = list(stored.get("rows", [])) + list(stored.get("noise_rows", [])) + list(stored.get("het_rows", []))
    problems = []
    for cell in sample_cells(part):
        match = [s for s in pool if _same_cell(cell, s)]
        if len(match) != 1:
            problems.append(f"{part}: Zelle {cell.get('gap')} nicht (eindeutig) in der Datei")
            continue
        problems += [f"{part} Zelle {cell.get('gap')}: {p}" for p in compare_cell(cell, match[0])]
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=["grenze", "zeitluecke", "streuung", "acc", "wellen"], action="append")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=str(DATA))
    args = ap.parse_args()
    parts = args.part or ["grenze", "zeitluecke", "streuung", "acc", "wellen"]
    bad = 0
    for part in parts:
        t0 = time.time()
        if args.check:
            problems = check(part, Path(args.out) / f"sst_{part}.json")
            print(f"{part}: {'in Ordnung' if not problems else str(len(problems)) + ' Abweichungen'} ({time.time() - t0:.0f} s)")
            for p in problems:
                print("   ", p)
            bad += len(problems)
        else:
            d = _clean(build(part))
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / f"sst_{part}.json").write_text(dump_json(d), encoding="utf-8")
            print(f"{part}: geschrieben ({time.time() - t0:.0f} s)")
    if args.check:
        print(f"GESAMT: {len(parts)} Teile geprüft, {bad} Abweichungen")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
