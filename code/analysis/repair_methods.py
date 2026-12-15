"""
Confronto grafico dei metodi di repair sviluppati finora sul CPA (richiesta del leader del 15/12/2026, figure in
paper/prova.tex), sulle istanze della A1 (campagna A) e della prova di scala con offset casuali (scale_random):
  - "global":  repair di ottobre, tolleranza uniforme τ su tutte le risorse;
  - "elastic": repair elastico, τ_r per risorsa dal modello elastico, poi solo il repair model
               (workflow/specs/repair-elastic.md);
  - "final":   metodo finale con il passo a zona (repair elastico senza obiettivo + passo sulla zona esatta,
               workflow/specs/repair-improvement.md);
  - "window":  metodo finale con il passo a finestre (workflow/specs/improvement-neighbourhoods.md).
Solo le istanze che hanno tutti e quattro i run (stesse impostazioni a parte il repair: NJ, M*, k).

Per ogni run:
  - Γ_H: primal gap di Berthold rispetto alla migliore soluzione nota dell'istanza, cioè il migliore incumbent del
    modello completo o la migliore delle quattro soluzioni dell'euristica (come in repair_compare.py, con quattro
    metodi invece di due); 1 se il run non ha una soluzione ammissibile;
  - t^H: tempo dell'euristica (heuristic_time), anche per i run falliti (tempo speso).
  - agenti rilasciati dal repair, in percentuale degli agenti dell'istanza (0 se l'unione dei cluster è già
    ammissibile).
Nei CSV Γ_H anche in percentuale (gamma_pct), per l'asse dei grafici.

Uscita, in paper/figures/results/ con prefisso repair_methods_cpa_: per ogni metodo un CSV dei run (punti dei grafici)
e uno dei boxplot per gruppo (q), con quartili e baffi di Γ_H (in %, falliti compresi a 100%) e di t^H (tutti i run).
Quartili con il metodo "inclusive" di statistics.quantiles; baffi di Tukey: il valore più lontano entro 1,5 volte lo
scarto interquartile dal box. A video una tabella per metodo e gruppo (n, buone soluzioni, falliti, mediane).
Agenti rilasciati: i metodi con le τ_r (elastic, final, window) rilasciano gli stessi agenti (lo decide il modello
elastico, prima del repair model e del passo); lo script lo controlla e scrive un solo CSV dei run e uno dei boxplot
con "global" ed "elastic" affiancati (repair_methods_cpa_released*.csv), spostati di ±RELEASED_SHIFT sull'asse x.

Uso (da code/):
    python analysis/repair_methods.py
    python analysis/repair_methods.py --out ../paper/figures/results
"""
import argparse
import csv
import hashlib
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scale_test import (load_runs, load_incumbents, load_infeasible_times, infeasible_shift, heuristic_ok,   # noqa: E402
                        primal_gap, GOOD)
from repair_compare import run_method, method_key, block_of   # noqa: E402

METHODS = ("global", "elastic", "final", "window")
FOLDERS = {"A1": "results/mcpa/campaign_A", "scala": "results/mcpa/scale_random"}
# posizione sull'asse x di ogni gruppo: A1 per q, poi uno spazio, poi la scala per q
X_POS = {("A1", 2): 1, ("A1", 4): 2, ("A1", 6): 3, ("A1", 9): 4, ("scala", 25): 6, ("scala", 49): 7, ("scala", 81): 8}
JITTER = 0.3
RELEASED_SHIFT = 0.2   # grafico degli agenti rilasciati: τ unica a sinistra, τ_r a destra di ogni gruppo


def jitter(instance_id: str) -> float:
    # spostamento orizzontale deterministico in [-JITTER, JITTER], uguale per la stessa istanza in tutti i grafici
    h = int(hashlib.sha1(instance_id.encode()).hexdigest(), 16) % 10_000
    return (h / 9_999 * 2 - 1) * JITTER


def collect(set_name: str, folder: str) -> list[dict]:
    runs = load_runs(folder)
    last = {r["id"]: r for r in runs}   # con più righe per lo stesso id vale l'ultima
    incumbents = load_incumbents(folder)
    infeasible_times = load_infeasible_times(folder)
    by_instance: dict[tuple, dict] = {}
    for r in last.values():
        if set_name == "A1" and block_of(r) != "A1":
            continue
        m = run_method(r)
        if m in METHODS:
            by_instance.setdefault((r["instance_id"], method_key(r)), {})[m] = r
    out = []
    for (iid, key), runs_m in sorted(by_instance.items()):
        if set_name == "A1" and (key[3] != "nj" or key[5] != 10 or key[4] != 700):
            continue   # ablazioni della A1 (partizione casuale, M, k): non sono la A1
        if not all(m in runs_m for m in METHODS):
            continue
        g = runs_m["global"]
        ref = g.get("global_reference") or g["id"]
        shift = infeasible_shift(g, infeasible_times)
        seq = [(t - (shift or 0.0), obj) for t, obj in incumbents.get(ref, [])]
        ubs = {m: (runs_m[m]["heuristic_UB"] if heuristic_ok(runs_m[m]) else None) for m in METHODS}
        cands = [obj for _, obj in seq] + [u for u in ubs.values() if u is not None]
        if not cands:
            continue
        best = min(cands)
        q = g.get("n_quadrants")
        for m in METHODS:
            r = runs_m[m]
            gamma = primal_gap(ubs[m], best)
            released = r.get("released_agents") or 0
            out.append({"method": m, "set": set_name, "q": q, "instance_id": iid,
                        "x": X_POS[(set_name, q)] + jitter(iid), "gamma": gamma,
                        "gamma_pct": 100 * gamma, "time": r.get("heuristic_time"),
                        "failed": int(ubs[m] is None), "code_version": r.get("code_version"),
                        "released": released, "released_pct": 100 * released / r["n_agents"]})
    return out


def box(values: list[float]) -> dict:
    """Quartili e baffi di Tukey di un gruppo di valori."""
    v = sorted(values)
    if len(v) == 1:
        q1 = med = q3 = v[0]
    else:
        q1, med, q3 = st.quantiles(v, n=4, method="inclusive")
    iqr = q3 - q1
    lw = min(x for x in v if x >= q1 - 1.5 * iqr)
    uw = max(x for x in v if x <= q3 + 1.5 * iqr)
    return {"lw": lw, "q1": q1, "med": med, "q3": q3, "uw": uw}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="../paper/figures/results", help="cartella dei CSV")
    args = parser.parse_args()

    recs = [rec for s, f in FOLDERS.items() for rec in collect(s, f)]
    os.makedirs(args.out, exist_ok=True)
    cols = ["set", "q", "instance_id", "x", "gamma", "gamma_pct", "time", "failed"]
    print(f"{'metodo':8} {'gruppo':10} {'n':>3} {'buone':>5} {'falliti':>7} {'Γ med':>8} {'Γ max':>7} "
          f"{'t med':>7} {'t max':>7}")
    for m in METHODS:
        rows = [r for r in recs if r["method"] == m]
        with open(os.path.join(args.out, f"repair_methods_cpa_{m}.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        box_rows = []
        for (s_, q), x in sorted(X_POS.items(), key=lambda kv: kv[1]):
            grp = [r for r in rows if r["set"] == s_ and r["q"] == q]
            if not grp:
                continue
            bg = box([r["gamma_pct"] for r in grp])
            bt = box([r["time"] for r in grp])
            box_rows.append({"set": s_, "q": q, "x": x, "n": len(grp),
                             **{f"gamma_{k}": v for k, v in bg.items()}, **{f"time_{k}": v for k, v in bt.items()}})
            print(f"{m:8} {s_ + ' q=' + str(q):10} {len(grp):3d} {sum(r['gamma'] <= GOOD for r in grp):5d} "
                  f"{sum(r['failed'] for r in grp):7d} {bg['med']:7.2f}% {100 * max(r['gamma'] for r in grp):6.1f}% "
                  f"{bt['med']:7.0f} {max(r['time'] for r in grp):7.0f}")
        with open(os.path.join(args.out, f"repair_methods_cpa_{m}_box.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(box_rows[0]))
            w.writeheader()
            w.writerows(box_rows)
        versions = sorted({r["code_version"] for r in rows})
        print(f"{m:8} versioni del codice: {versions}")
    # agenti rilasciati: stessi agenti per i tre metodi con le τ_r, quindi un solo grafico con τ unica e τ_r
    rel = {(r["instance_id"], r["method"]): r["released"] for r in recs}
    iids = sorted({r["instance_id"] for r in recs})
    diff = [i for i in iids if len({rel[(i, m)] for m in ("elastic", "final", "window")}) > 1]
    print(f"\nagenti rilasciati: istanze in cui elastic, final e window rilasciano agenti diversi: {len(diff)}"
          + (f" (per esempio {diff[0]})" if diff else ""))
    pts, box_rows = [], []
    for m, sign in (("global", -1), ("elastic", 1)):
        rows = [r for r in recs if r["method"] == m]
        pts += [{"method": m, "uniform": int(m == "global"), "set": r["set"], "q": r["q"],
                 "instance_id": r["instance_id"],
                 "x": X_POS[(r["set"], r["q"])] + sign * RELEASED_SHIFT + jitter(r["instance_id"]) / 2,
                 "released": r["released"], "released_pct": r["released_pct"]} for r in rows]
        for (s_, q), x in sorted(X_POS.items(), key=lambda kv: kv[1]):
            grp = [r["released_pct"] for r in rows if r["set"] == s_ and r["q"] == q]
            b = box(grp)
            box_rows.append({"method": m, "set": s_, "q": q, "x": x + sign * RELEASED_SHIFT, "n": len(grp),
                             **{f"released_{k}": v for k, v in b.items()}})
            print(f"  {m:8} {s_ + ' q=' + str(q):10} rilasciati mediana {b['med']:5.1f}%, max {max(grp):5.1f}%, "
                  f"senza rilascio {sum(v == 0 for v in grp)}")
    for name, data in (("released", pts), ("released_box", box_rows)):
        with open(os.path.join(args.out, f"repair_methods_cpa_{name}.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    times = [r["time"] for r in recs]
    gammas = [r["gamma"] for r in recs if r["gamma"] > 0]
    print(f"\nper le scale comuni: t^H da {min(times):.1f} a {max(times):.0f} s; Γ_H > 0 da {min(gammas):.2e} "
          f"a {max(gammas):.2f}; Γ_H = 0 in {sum(r['gamma'] == 0 for r in recs)} run")


if __name__ == "__main__":
    main()
