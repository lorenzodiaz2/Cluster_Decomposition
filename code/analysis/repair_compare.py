"""
Confronto tra il repair attuale (repair_mode = "global") e un repair alternativo istanza per istanza: il repair per
componenti ("components", Task 4 di workflow/specs/repair-components.md, di default) o il repair elastico ("elastic",
Task 4 di workflow/specs/repair-elastic.md, con --other elastic). Con il repair elastico si riportano anche le misure
per giro: repair model e modelli elastici risolti, tempo dei modelli elastici, Σ τ del primo giro.

Per ogni istanza con entrambi i run (stesso metodo a parte il repair):
  - agenti (o clienti) rilasciati, ammissibilità, tempo del repair e dell'euristica (t^H);
  - Γ_H di ciascun repair rispetto alla stessa migliore soluzione nota dell'istanza (migliore incumbent del modello
    completo o una delle due soluzioni dell'euristica), buona soluzione se Γ_H ≤ 1/11;
  - vittoria D1: t^H ≤ time limit, Γ_H ≤ 1/11 e Γ_H < Γ_F(t^H) (o nessun incumbent del modello completo entro t^H),
    come in analysis/scale_test.py, con i tempi del CPA corretti per i tentativi infeasible.

Criterio di scelta del repair per il paper (fissato il 30/11/2026, prima di guardare i nuovi dati), per gruppo di
istanze, in ordine lessicografico: 1. vittorie D1; 2. buone soluzioni; 3. run ammissibili, poi tempo dell'euristica;
4. a parità di tutto il repair attuale. Due repair sono pari su un criterio se differiscono di al più il 5% dei run del
gruppo, almeno 1 run (1 su 18 in scale_random, 6 su 120 nella A1).
Controlli: run con errore per repair, versioni del codice, e se le fasi prima del repair (cluster, risorse critiche
iniziali, obiettivi dei cluster) coincidono nei due run; se no, il criterio si riporta anche solo sulle istanze coerenti.

Run fatti in parallelo (29/11/2026, H25): i run di una stessa cartella i cui intervalli di esecuzione si sovrappongono
sono segnalati; per loro valgono rilasci e ammissibilità, non i tempi, quindi il confronto sulle vittorie D1 (che
dipende da t^H) si riporta anche senza le istanze interessate. Con più righe per lo stesso id vale l'ultima.

Uso (da code/):
    python analysis/repair_compare.py results/mcpa/scale_random results/mcpa/scale_test
    python analysis/repair_compare.py results/mcpa/scale_random results/mcpa/campaign_A --other elastic
    python analysis/repair_compare.py <cartella> ... --csv <file.csv>
Su Windows lanciare con PYTHONIOENCODING=utf-8.
"""
import argparse
import csv
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scale_test import (load_runs, load_incumbents, load_infeasible_times, infeasible_shift, heuristic_ok,   # noqa: E402
                        primal_gap, GOOD, DEFAULT_TIME_LIMIT)

OTHERS = ("components", "elastic")       # repair alternativi confrontati con quello attuale ("global")
LABEL = {"global": "attuale", "components": "componenti", "elastic": "elastico"}
# parità su un criterio: differenza di al più il 5% dei run del gruppo, almeno 1 run (1 su 18 in scale_random, 6 su 120
# nella A1; decisione del leader del 01/12/2026, prima dei dati della A1)
TIE_SHARE = 0.05


def tie_threshold(n: int) -> int:
    return max(1, round(TIE_SHARE * n))


def method_key(r: dict) -> tuple:
    return (r.get("sim_weighting"), r.get("sim_beta"), r.get("resource_weights"), r.get("partitioner"),
            r.get("max_cluster_size"), r.get("k"), float(r.get("sim_activation_lambda", 0.0)))


def interval(r: dict):
    start = datetime.fromisoformat(r["started_at"])
    dur = sum(r.get(k) or 0.0 for k in ("instance_time", "heuristic_time"))
    if r.get("global_reference") == r["id"]:
        dur += r.get("global_time") or 0.0
    return start, start + timedelta(seconds=dur)


def released(r: dict):
    return r.get("released_agents", r.get("released_clients"))


def load_cluster_objs(folder: str) -> dict[str, dict]:
    """Obiettivo di ogni cluster per id del run (clusters.csv; con righe ripetute dello stesso cluster vale l'ultima)."""
    path = os.path.join(folder, "clusters.csv")
    out: dict[str, dict] = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            obj = rec.get("obj")
            out.setdefault(rec["id"], {})[rec["cluster"]] = float(obj) if obj not in (None, "") else None
    return out


def same_before_repair(g: dict, c: dict, cluster_objs: dict) -> bool | None:
    """
    Le fasi prima del repair (similarità, partizione, sottoproblemi, unione) hanno dato lo stesso risultato nei due run?
    Confronta numero di cluster, risorse critiche iniziali e obiettivi dei cluster. I run da confrontare possono venire
    da versioni diverse del codice (A1 del CPA: repair attuale di ottobre, componenti di dicembre): se queste fasi
    differiscono, la differenza tra i due run non viene solo dal repair. None se i dati non bastano.
    """
    keys = ("n_clusters", "initial_critical_resources", "merge_feasible")
    if any(g.get(k) != c.get(k) for k in keys):
        return False
    og, oc = cluster_objs.get(g["id"]), cluster_objs.get(c["id"])
    if not og or not oc:
        return None
    return og == oc


def compare_folder(folder: str, other: str = "components") -> list[dict]:
    modes = ("global", other)
    runs = load_runs(folder)
    cluster_objs = load_cluster_objs(folder)
    incumbents = load_incumbents(folder)
    infeasible_times = load_infeasible_times(folder)
    last = {}
    dup = set()
    for r in runs:
        if r["id"] in last:
            dup.add(r["id"])
        last[r["id"]] = r
    rows = list(last.values())

    # run sovrapposti nel tempo (processi in parallelo): tutte le righe, anche quelle doppie
    ivals = [(interval(r), r["id"]) for r in runs if r.get("started_at")]
    overlapped = set(dup)
    for i, ((a0, a1), ida) in enumerate(ivals):
        for (b0, b1), idb in ivals[i + 1:]:
            if ida != idb and a0 < b1 and b0 < a1:
                overlapped.update((ida, idb))

    by_instance = {}
    for r in rows:
        if r.get("improve", False):
            # repair con il passo di miglioramento (workflow/specs/repair-improvement.md): stesso repair_mode dei run
            # senza passo, ma è un altro metodo; fuori da questo confronto (le righe vecchie non hanno il campo)
            continue
        by_instance.setdefault((r["instance_id"], method_key(r)), {})[r.get("repair_mode", "global")] = r
    out = []
    for (iid, _), pair in sorted(by_instance.items()):
        if not all(m in pair for m in modes):
            continue
        g, c = pair["global"], pair[other]
        ref = g.get("global_reference") or g["id"]
        shift = infeasible_shift(g, infeasible_times)
        seq = [(t - (shift or 0.0), obj) for t, obj in incumbents.get(ref, [])]
        ubs = {m: (pair[m]["heuristic_UB"] if heuristic_ok(pair[m]) else None) for m in modes}
        cands = [obj for _, obj in seq] + [u for u in ubs.values() if u is not None]
        if not cands:
            continue
        best = min(cands)
        tl = g.get("global_time_limit") or DEFAULT_TIME_LIMIT
        rec = {"folder": folder, "instance_id": iid, "q": g.get("n_quadrants"),
               "offset_set": (g.get("family_params") or {}).get("offset_set", g.get("offset")),
               "uncorrected": shift is None}
        for m in modes:
            r = pair[m]
            ok = ubs[m] is not None
            t_h = r.get("heuristic_time") if ok else None
            g_h = primal_gap(ubs[m], best)
            if ok:
                before = [obj for t, obj in seq if t <= min(t_h, tl)]
                g_f = primal_gap(before[-1] if before else None, best)
            else:
                g_f = None
            win = bool(ok and t_h <= tl and g_h <= GOOD and g_h < g_f)
            rec.update({f"{m}_feasible": ok, f"{m}_released": released(r), f"{m}_repair_time": r.get("repair_time"),
                        f"{m}_t_h": t_h, f"{m}_gamma": g_h, f"{m}_good": ok and g_h <= GOOD, f"{m}_gamma_F_tH": g_f,
                        f"{m}_win": win, f"{m}_overlap": r["id"] in overlapped, f"{m}_error": r.get("error"),
                        f"{m}_code_version": r.get("code_version")})
        if other == "components":
            rec["n_components"] = c.get("repair_n_components")
        else:
            # misure per giro del repair elastico (E9 di repair-elastic.md); per il repair attuale solo i repair model
            objs = c.get("repair_elastic_objs") or []
            rec.update({"global_n_repair_models": g.get("repair_n_resolutions"),
                        "elastic_n_repair_models": c.get("repair_n_resolutions"),
                        "elastic_n_elastic": c.get("repair_n_elastic"),
                        "elastic_elastic_time": sum(c.get("repair_elastic_times") or []),
                        "elastic_first_sum_tau": objs[0] if objs else None,
                        "elastic_released_per_round": c.get("repair_elastic_released")})
        rec["same_before_repair"] = same_before_repair(g, c, cluster_objs)
        rec["times_unreliable"] = rec["global_overlap"] or rec[f"{other}_overlap"]
        out.append(rec)
    return out


def decide(recs: list[dict], other: str = "components") -> tuple[str, list[str]]:
    lines = []
    name_o = LABEL[other]
    crit = [("vittorie D1", "win"), ("buone soluzioni", "good"), ("ammissibili", "feasible")]
    for name, key in crit:
        a = sum(1 for r in recs if r[f"global_{key}"])
        b = sum(1 for r in recs if r[f"{other}_{key}"])
        lines.append(f"{name}: attuale {a}, {name_o} {b}")
        if abs(a - b) > tie_threshold(len(recs)):
            return ("attuale" if a > b else name_o), lines
    tg = sorted(r["global_t_h"] for r in recs if r["global_t_h"] is not None)
    tc = sorted(r[f"{other}_t_h"] for r in recs if r[f"{other}_t_h"] is not None)
    lines.append(f"tempo: a parità sui tre criteri; t^H mediano attuale {tg[len(tg) // 2] if tg else '-'}, "
                 f"{name_o} {tc[len(tc) // 2] if tc else '-'} (il tempo decide solo se netto: lo valuta il leader)")
    return "pari sui criteri 1–3 (di default il repair attuale)", lines


def main():
    parser = argparse.ArgumentParser(description="Confronto tra il repair attuale e un repair alternativo (Task 4 di "
                                                 "repair-components.md e di repair-elastic.md)")
    parser.add_argument("folders", nargs="+", help="cartelle con results.jsonl (ed eventualmente incumbents.csv)")
    parser.add_argument("--other", default="components", choices=OTHERS,
                        help="repair da confrontare con quello attuale (default: components)")
    parser.add_argument("--csv", default=None, help="scrive anche la tabella per istanza in questo file CSV")
    args = parser.parse_args()
    o = args.other
    short = {"components": "comp", "elastic": "elast"}[o]

    def f(v, spec=".3f"):
        return "-" if v is None else format(v, spec)

    all_recs = []
    for folder in args.folders:
        recs = compare_folder(folder, o)
        all_recs += recs
        print(f"== {folder}: {len(recs)} istanze con entrambi i repair")
        last_col = "componenti" if o == "components" else "repair model (att → elast) | modelli elastici | Σ τ al 1° giro"
        print(f"q | offset | rilasciati (att → {short}) | ammissibile | Γ_H (att → {short}) | buona | Γ_F(t^H) | t^H s | D1 | "
              f"{last_col} | tempi non affidabili")
        for r in sorted(recs, key=lambda r: (r["q"] or 0, str(r["offset_set"]))):
            if o == "components":
                extra = f"{r['n_components']}"
            else:
                extra = (f"{r['global_n_repair_models']} → {r['elastic_n_repair_models']} | {r['elastic_n_elastic']} | "
                         f"{f(r['elastic_first_sum_tau'], '.0f')}")
            print(f"{r['q']} | {r['offset_set']} | {r['global_released']} → {r[f'{o}_released']} | "
                  f"{r['global_feasible']} → {r[f'{o}_feasible']} | {f(r['global_gamma'])} → {f(r[f'{o}_gamma'])} | "
                  f"{r['global_good']} → {r[f'{o}_good']} | {f(r['global_gamma_F_tH'])} → {f(r[f'{o}_gamma_F_tH'])} | "
                  f"{f(r['global_t_h'], '.0f')} → {f(r[f'{o}_t_h'], '.0f')} | {r['global_win']} → {r[f'{o}_win']} | "
                  f"{extra} | {'sì' if r['times_unreliable'] else ''}")
        fewer = sum(1 for r in recs if r["global_released"] is not None and r[f"{o}_released"] is not None
                    and r[f"{o}_released"] < r["global_released"])
        same = sum(1 for r in recs if r["global_released"] is not None and r[f"{o}_released"] == r["global_released"])
        print(f"rilasci: meno con {'i componenti' if o == 'components' else 'il repair elastico'} in {fewer}, "
              f"uguali in {same}, su {len(recs)}")
        if o == "elastic" and recs:
            both = [r for r in recs if r["global_feasible"] and r["elastic_feasible"]]
            worse = sum(1 for r in both if r["elastic_gamma"] > r["global_gamma"] + 1e-12)
            better = sum(1 for r in both if r["elastic_gamma"] < r["global_gamma"] - 1e-12)
            rep_t = [r["elastic_repair_time"] for r in recs if r["elastic_repair_time"] is not None]
            el_t = sum(r["elastic_elastic_time"] for r in recs)
            print(f"dove sono ammissibili entrambi ({len(both)}): Γ_H peggiore con il repair elastico in {worse}, "
                  f"migliore in {better}; tempo dei modelli elastici {el_t:.0f} s su {sum(rep_t):.0f} s di repair elastico")
        for m, name in (("global", "attuale"), (o, LABEL[o])):
            errs = [r for r in recs if r[f"{m}_error"]]
            vers = sorted({str(r[f"{m}_code_version"]) for r in recs})
            print(f"repair {name}: run con errore {len(errs)}"
                  + (f" (es. {errs[0][f'{m}_error']})" if errs else "") + f"; versioni del codice {vers}")
        sb = [r["same_before_repair"] for r in recs]
        print(f"fasi prima del repair uguali nei due run (cluster, risorse critiche iniziali, obiettivi dei cluster): "
              f"sì {sb.count(True)}, no {sb.count(False)}, dati insufficienti {sb.count(None)}")
        choice, lines = decide(recs, o)
        for line in lines:
            print("  " + line)
        print(f"  scelta secondo il criterio: {choice}")
        if sb.count(False):
            same_recs = [r for r in recs if r["same_before_repair"]]
            choice2, lines2 = decide(same_recs, o)
            print(f"  solo le {len(same_recs)} istanze con le fasi prima del repair uguali: "
                  + "; ".join(lines2) + f" -> {choice2}")
        reliable = [r for r in recs if not r["times_unreliable"]]
        if len(reliable) < len(recs):
            print(f"  senza le {len(recs) - len(reliable)} istanze con tempi non affidabili: vittorie D1 attuale "
                  f"{sum(r['global_win'] for r in reliable)}, {LABEL[o]} {sum(r[f'{o}_win'] for r in reliable)} "
                  f"su {len(reliable)}")
        if any(r["uncorrected"] for r in recs):
            print(f"  attenzione: {sum(r['uncorrected'] for r in recs)} istanze con tempi del modello completo non corretti")
        print()

    if args.csv and all_recs:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(all_recs[0].keys()))
            w.writeheader()
            w.writerows(all_recs)


if __name__ == "__main__":
    main()
