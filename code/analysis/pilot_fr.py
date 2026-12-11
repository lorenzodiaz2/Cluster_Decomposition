"""
Analisi del pilota sui costi di attivazione nella similarità (Task 4 di workflow/specs/similarity-activation.md).

Per ogni istanza del pilota e ogni λ confronta il run con il termine cooperativo (sim_activation_lambda = λ) con il run
attuale sulla stessa istanza (λ = 0, stessa similarità, partizione NJ, repair attuale):
  - scarto dal modello completo finale (colonna gap: 100 · (UB euristica − UB globale) / UB globale);
  - facility aperte in più rispetto al modello completo; numero di cluster; tempo dell'euristica e rapporto con λ = 0;
  - vittoria D1 (stessa definizione di analysis/scale_test.py).

Criterio di successo (fissato prima dei dati): un λ è accettato se
  1. sulle 6 istanze MS-CFL con ω ≥ 0 (q = 25) lo scarto mediano è ≤ 1.3%;
  2. sulle 3 istanze MS-CFL con ω = −6 lo scarto sale al più di 0.1 punti percentuali per istanza rispetto a λ = 0;
  3. stessa regola sulle 15 istanze SS-CFL della A1;
  4. la mediana, sulle 9 istanze MS-CFL, del rapporto tra tempo dell'euristica con λ e con λ = 0 è ≤ 1.10.
Tra i λ accettati si sceglie quello con lo scarto mediano più basso al punto 1, a parità il più piccolo; se nessun λ è
accettato il pilota va male.

Uso (da code/):
    python analysis/pilot_fr.py
    python analysis/pilot_fr.py --sd results/cfl/sd/scale_test --ss results/cfl/ss/campaign_A --csv <file.csv>
Su Windows lanciare con PYTHONIOENCODING=utf-8 (stampa λ, Γ, ω).
"""
import argparse
import csv
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scale_test import load_runs, load_incumbents, analyse_run   # noqa: E402

IMPROVE_MAX = 1.3        # punto 1: scarto mediano massimo (%)
CONTROL_MAX = 0.1        # punti 2 e 3: aumento massimo dello scarto per istanza (punti percentuali)
TIME_RATIO_MAX = 1.10    # punto 4


def method_key(r: dict) -> tuple:
    # stesso metodo a parte λ: similarità, pesi, partizione, repair (passo di miglioramento compreso), M, k
    return (r.get("sim_weighting"), r.get("sim_beta"), r.get("resource_weights"), r.get("partitioner"),
            r.get("repair_mode", "global"), r.get("max_cluster_size"), r.get("k"), r.get("sim_activation_h", "linear"),
            r.get("improve", False), r.get("repair_objective", True), r.get("improve_mode", "zone"),
            r.get("repair_budget"))


def collect(folder: str) -> tuple[dict, dict, list[str]]:
    """
    Run del pilota per (istanza, λ) e run di riferimento con λ = 0 per istanza (stesso metodo a parte λ; con più righe
    per lo stesso id si tiene l'ultima). Restituisce anche gli avvisi (versioni del codice dei riferimenti, mancanze).
    """
    runs = load_runs(folder)
    incumbents = load_incumbents(folder)
    last = {}
    for r in runs:
        last[r["id"]] = r                               # righe doppie dello stesso run: vale l'ultima
    pilot = {}
    for r in last.values():
        lam = float(r.get("sim_activation_lambda", 0.0))
        if lam > 0:
            pilot[(r["instance_id"], lam)] = r
    keys = {method_key(r) for r in pilot.values()}
    if len(keys) > 1:
        raise SystemExit(f"{folder}: i run del pilota usano metodi diversi a parte λ: {keys}")
    key = keys.pop() if keys else None
    base = {}
    for r in last.values():
        if float(r.get("sim_activation_lambda", 0.0)) == 0.0 and method_key(r) == key:
            base[r["instance_id"]] = r                  # in ordine di file: vale l'ultima riga per istanza
    warnings = []
    missing = sorted({i for i, _ in pilot} - set(base))
    if missing:
        warnings.append(f"{folder}: nessun run con λ = 0 per {len(missing)} istanze del pilota (es. {missing[0]})")
    versions = sorted({base[i].get("code_version") for i, _ in pilot if i in base})
    warnings.append(f"{folder}: versioni del codice dei run con λ = 0: {versions}")
    return {"pilot": pilot, "base": base, "incumbents": incumbents}, key, warnings


def row_measures(r: dict, incumbents: dict) -> dict:
    a = analyse_run(r, incumbents, {})
    extra = None
    if r.get("heuristic_n_open_facilities") is not None and r.get("global_n_open_facilities") is not None:
        extra = r["heuristic_n_open_facilities"] - r["global_n_open_facilities"]
    return {"gap": r.get("gap"), "extra_open": extra, "n_clusters": r.get("n_clusters"),
            "t_h": r.get("heuristic_time"), "win": bool(a and a["win"]), "error": r.get("error")}


def main():
    parser = argparse.ArgumentParser(description="Pilota sui costi di attivazione nella similarità (Task 4)")
    parser.add_argument("--sd", default="results/cfl/sd/scale_test", help="cartella MS-CFL")
    parser.add_argument("--ss", default="results/cfl/ss/campaign_A", help="cartella SS-CFL")
    parser.add_argument("--csv", default=None, help="scrive anche la tabella per istanza in questo file CSV")
    args = parser.parse_args()

    data, warnings, table = {}, [], []
    for variant, folder in (("sd", args.sd), ("ss", args.ss)):
        d, _, w = collect(folder)
        data[variant] = d
        warnings += w
    lambdas = sorted({lam for v in data.values() for _, lam in v["pilot"]})

    # tabella per istanza
    for variant in ("sd", "ss"):
        d = data[variant]
        for (iid, lam), r in sorted(d["pilot"].items(), key=lambda kv: (kv[0][1], kv[1]["offset"], kv[0][0])):
            b = d["base"].get(iid)
            m = row_measures(r, d["incumbents"])
            m0 = row_measures(b, d["incumbents"]) if b else None
            table.append({
                "variant": variant, "lambda": lam, "instance_id": iid, "q": r["n_quadrants"], "offset": r["offset"],
                "gap_0": m0["gap"] if m0 else None, "gap": m["gap"],
                "delta_gap": (m["gap"] - m0["gap"]) if m0 and m["gap"] is not None and m0["gap"] is not None else None,
                "extra_open_0": m0["extra_open"] if m0 else None, "extra_open": m["extra_open"],
                "n_clusters_0": m0["n_clusters"] if m0 else None, "n_clusters": m["n_clusters"],
                "t_h_0": m0["t_h"] if m0 else None, "t_h": m["t_h"],
                "time_ratio": (m["t_h"] / m0["t_h"]) if m0 and m["t_h"] and m0["t_h"] else None,
                "win_0": m0["win"] if m0 else None, "win": m["win"], "error": m["error"],
            })

    def sel(variant, lam, pred=lambda t: True):
        return [t for t in table if t["variant"] == variant and t["lambda"] == lam and pred(t)]

    def med(values):
        values = [v for v in values if v is not None]
        return st.median(values) if values else None

    def f(v, spec=".2f"):
        return "-" if v is None else format(v, spec)

    for w in warnings:
        print("nota:", w)
    print()

    # riferimento λ = 0
    base_sd = [t for t in table if t["variant"] == "sd" and t["lambda"] == lambdas[0]] if lambdas else []
    print("λ = 0 (run attuali): scarto mediano MS-CFL ω ≥ 0 =",
          f(med([t["gap_0"] for t in base_sd if t["offset"] >= 0])), "%")
    print()

    header = ["λ", "1 scarto med ω≥0 (%)", "2 max Δ ω=−6 (pp)", "3 max Δ SS (pp)", "4 rapporto tempi med",
              "aperte in più med ω≥0 (0 → λ)", "cluster med ω≥0 (0 → λ)", "vittorie D1 MS (0 → λ)", "errori", "esito"]
    print(" | ".join(header))
    accepted = []
    for lam in lambdas:
        pos = sel("sd", lam, lambda t: t["offset"] >= 0)
        neg = sel("sd", lam, lambda t: t["offset"] < 0)
        ss = sel("ss", lam)
        allsd = sel("sd", lam)
        c1 = med([t["gap"] for t in pos])
        c2 = max((t["delta_gap"] for t in neg if t["delta_gap"] is not None), default=None)
        c3 = max((t["delta_gap"] for t in ss if t["delta_gap"] is not None), default=None)
        c4 = med([t["time_ratio"] for t in allsd])
        errors = sum(1 for t in allsd + ss if t["error"])
        complete = len(pos) == 6 and len(neg) == 3 and len(ss) == 15 and all(t["delta_gap"] is not None for t in neg + ss)
        ok = (complete and errors == 0 and c1 is not None and c1 <= IMPROVE_MAX and c2 is not None and c2 <= CONTROL_MAX
              and c3 is not None and c3 <= CONTROL_MAX and c4 is not None and c4 <= TIME_RATIO_MAX)
        if ok:
            accepted.append((c1, lam))
        esito = "accettato" if ok else ("incompleto" if not complete else "scartato")
        print(" | ".join([f(lam, "g"), f(c1), f(c2), f(c3), f(c4),
                          f"{f(med([t['extra_open_0'] for t in pos]), 'g')} → {f(med([t['extra_open'] for t in pos]), 'g')}",
                          f"{f(med([t['n_clusters_0'] for t in pos]), 'g')} → {f(med([t['n_clusters'] for t in pos]), 'g')}",
                          f"{sum(1 for t in allsd if t['win_0'])} → {sum(1 for t in allsd if t['win'])} su {len(allsd)}",
                          str(errors), esito]))
    print()
    if accepted:
        best = min(accepted)
        print(f"Esito: il pilota va bene; λ scelto = {best[1]:g} (scarto mediano ω ≥ 0 = {best[0]:.2f}%)")
    else:
        print("Esito: nessun λ rispetta tutti i criteri: il pilota va male")
    print()

    # dettaglio per istanza
    print("Dettaglio per istanza (scarto %, aperte in più, cluster, tempo s, vittoria D1; prima λ = 0, poi λ)")
    for lam in lambdas:
        for variant in ("sd", "ss"):
            for t in sel(variant, lam):
                print(f"  λ={lam:g} {variant} q={t['q']} ω={t['offset']:>2}  scarto {f(t['gap_0'])} → {f(t['gap'])}"
                      f"  aperte {f(t['extra_open_0'], 'g')} → {f(t['extra_open'], 'g')}"
                      f"  cluster {f(t['n_clusters_0'], 'g')} → {f(t['n_clusters'], 'g')}"
                      f"  t {f(t['t_h_0'], '.0f')} → {f(t['t_h'], '.0f')}  D1 {t['win_0']} → {t['win']}"
                      + (f"  ERRORE {t['error']}" if t["error"] else ""))

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0].keys()) if table else ["variant"])
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    main()
