"""
Confronto tra il repair attuale (repair_mode = "global") e un repair alternativo istanza per istanza: il repair per
componenti ("components", Task 4 di workflow/specs/repair-components.md, di default) o il repair elastico ("elastic",
Task 4 di workflow/specs/repair-elastic.md, con --other elastic) o il repair elastico con il passo di miglioramento
("improve", Task 5 di workflow/specs/repair-improvement.md, con --other improve) o il metodo finale (repair elastico
senza obiettivo + passo, "final", Task 7 della stessa spec, con --other final). Con il repair elastico si riportano
anche le misure per giro: repair model e modelli elastici risolti, tempo dei modelli elastici, Σ τ del primo giro. Con il
passo le misure di I6: guadagno del passo rispetto al repair elastico da solo (costo prima e dopo il passo), zona,
modello del passo, unità scese, attivazioni chiuse; nel CFL i run senza repair (soluzione unita ammissibile, passo
senza repair, I4) si riportano anche separati da quelli con repair.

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
    python analysis/repair_compare.py results/mcpa/scale_random results/mcpa/campaign_A --other improve
    python analysis/repair_compare.py results/mcpa/scale_random results/mcpa/campaign_A --other final
    python analysis/repair_compare.py results/mcpa/campaign_A results/mcpa/campaign_B --other window
    python analysis/repair_compare.py <cartella> ... --csv <file.csv>

Passo a finestre (--other window, Task 11 di workflow/specs/improvement-neighbourhoods.md): il confronto è con il
metodo finale con il passo a zona ("final"), non con il repair attuale; stesso criterio, applicato alla cartella e a
ogni blocco della campagna (A1–A4, B1–B3; nei lotti di scala il gruppo è la cartella), più le misure del passo (W5) e i
run con t^H oltre il time limit.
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

OTHERS = ("components", "elastic", "improve", "final", "window")   # metodi alternativi
LABEL = {"global": "attuale", "components": "componenti", "elastic": "elastico", "improve": "elastico + passo",
         "final": "metodo finale", "window": "passo a finestre"}
WITH_STEP = ("improve", "final", "window")   # metodi con il passo di miglioramento
# passi alternativi (workflow/specs/improvement-neighbourhoods.md, Task 11): si confrontano con il metodo finale (passo a
# zona, "final"), non con il repair attuale; gli altri metodi con il repair attuale ("global")
STEP_VARIANTS = ("window",)
BASE_LABEL = {"global": "attuale", "final": "passo a zona"}
SHORT = {"global": "att", "final": "zona", "components": "comp", "elastic": "elast", "improve": "passo",
         "window": "fin"}


def base_of(other: str) -> str:
    return "final" if other in STEP_VARIANTS else "global"


# blocchi delle campagne, come block_label_A e block_label_B di main.py e main_cfl.py (valori base copiati da lì)
CPA_BASE = {"resources_capacity": 5, "demand": (5, 5), "n_pairs_per_quadrant": 140}
CFL_BASE = {"capacity_ratio": 3.0, "opening_cost_scale": 1.0, "n_clients_per_quadrant": {"ss": 150, "sd": 400}}


def block_of(r: dict) -> str:
    """
    Blocco della campagna a cui appartiene il run (gruppo del criterio di Task 11): A1–A4 nella campagna A, B1–B3 (con la
    dimensione) nella campagna B; None nei lotti di scala, dove il gruppo è la cartella.
    """
    fp = r.get("family_params") or {}
    if r.get("family") != "quadrants":
        size = f"n={r.get('n_pairs') or r.get('n_clients')}"
        if r.get("family") == "hotspots":
            return f"B2 hotspots, {size}"
        if r.get("remove_rnd_nodes_flag") or fp.get("obstacles"):
            return f"B3 obstacles, {size}"
        return f"B1 uniform, {size}"
    if "offset_set" in fp or "row_offsets" in fp or "capacity_max" in fp:
        return None
    if r.get("n_clients") is not None:   # CFL
        if r.get("capacity_ratio") != CFL_BASE["capacity_ratio"]:
            return f"A2 r={r.get('capacity_ratio'):g}"
        if r.get("opening_cost_scale") != CFL_BASE["opening_cost_scale"]:
            return f"A3 opening cost x{r.get('opening_cost_scale'):g}"
        base_n = CFL_BASE["n_clients_per_quadrant"].get(r.get("variant"))
        if r.get("n_clients_per_quadrant") != base_n:
            return f"A4 rho={r.get('n_clients_per_quadrant') / base_n:.2f}"
        return "A1"
    if r.get("resources_capacity") != CPA_BASE["resources_capacity"]:
        return f"A2 c={r.get('resources_capacity')}"
    if (r.get("demand_min"), r.get("demand_max")) != CPA_BASE["demand"]:
        return f"A3 demand {r.get('demand_min')}-{r.get('demand_max')}"
    if r.get("n_pairs_per_quadrant") != CPA_BASE["n_pairs_per_quadrant"]:
        return f"A4 rho={r.get('n_pairs_per_quadrant') / CPA_BASE['n_pairs_per_quadrant']:g}"
    return "A1"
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


def run_method(r: dict):
    """
    Repair del run: repair_mode, oppure "improve" per il repair elastico con il passo di miglioramento, "final" per il
    metodo finale (lo stesso con il repair senza obiettivo, I11); None per le altre combinazioni con il passo (per
    esempio repair attuale + passo), che non entrano in nessun confronto. Le righe vecchie non hanno il campo
    repair_objective: vale il default. Il passo a vicinati (improve_mode = "neighbourhood",
    workflow/specs/improvement-neighbourhoods.md) è un altro metodo, "neighbourhood": le sue righe stanno nelle stesse
    cartelle del metodo finale e non devono sostituirle (revisione del code-reviewer dell'11/12/2026); il confronto è
    nel Task 6 della stessa spec. Lo stesso vale per il passo a finestre (improve_mode = "window", revisione del
    12/12/2026): metodo "window".
    """
    if r.get("improve", False):
        if r.get("repair_mode") != "elastic":
            return None
        if r.get("improve_mode", "zone") != "zone":
            return r["improve_mode"] if not r.get("repair_objective", True) else None
        return "improve" if r.get("repair_objective", True) else "final"
    return r.get("repair_mode", "global")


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
    base = base_of(other)
    modes = (base, other)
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
        # repair con il passo di miglioramento (workflow/specs/repair-improvement.md): stesso repair_mode dei run senza
        # passo, ma è un altro metodo ("improve"); le righe vecchie non hanno il campo
        m = run_method(r)
        if m is None:
            continue
        by_instance.setdefault((r["instance_id"], method_key(r)), {})[m] = r
    out = []
    for (iid, _), pair in sorted(by_instance.items()):
        if not all(m in pair for m in modes):
            continue
        g, c = pair[base], pair[other]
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
        elif other in WITH_STEP:
            # misure del passo (I6 di repair-improvement.md); merge_feasible separa i run senza repair (I4)
            start, end = c.get("improve_obj_start"), c.get("improve_obj")
            el = pair.get("elastic")
            rec.update({"merge_feasible": c.get("merge_feasible"), "improve_ran": c.get("improve_ran"),
                        "improve_status": c.get("improve_status"),
                        "improve_gain": (100 * (start - end) / start if start and end is not None else None),
                        "improve_obj_start": start, "improve_obj": end,
                        "elastic_alone_UB": (el["heuristic_UB"] if el is not None and heuristic_ok(el) else None),
                        "improve_zone_entities": c.get("improve_zone_entities"),
                        "improve_zone_resources": c.get("improve_zone_resources"),
                        "improve_blocked_units": c.get("improve_blocked_units"),
                        "improve_time": ((c.get("improve_model_time") or 0) + (c.get("improve_resolution_time") or 0)
                                         if c.get("improve_ran") is not None else None),
                        "improve_time_to_best": c.get("improve_time_to_best"),
                        "improve_units_moved": c.get("improve_units_moved"),
                        "improve_units_down": c.get("improve_units_down"),
                        "improve_activations_closed": c.get("improve_activations_closed"),
                        "improve_activations_opened": c.get("improve_activations_opened"),
                        "repair_last_first_solution_time": c.get("repair_last_first_solution_time"),
                        "repair_last_resolution_time": c.get("repair_last_resolution_time")})
            if other in STEP_VARIANTS:
                # Task 11 di improvement-neighbourhoods.md: blocco della campagna (nei lotti di scala il gruppo è la
                # cartella), misure del passo nuovo (W5) e tempo del passo a zona per confronto
                rec.update({"block": block_of(g) if "campaign" in os.path.basename(os.path.normpath(folder)) else None,
                            "base_improve_status": g.get("improve_status"),
                            "base_improve_time": ((g.get("improve_model_time") or 0) + (g.get("improve_resolution_time") or 0)
                                                  if g.get("improve_ran") is not None else None),
                            "improve_stop_reason": c.get("improve_stop_reason"),
                            "improve_n_passes": c.get("improve_n_passes"),
                            "improve_n_subproblems": c.get("improve_n_subproblems"),
                            "improve_n_improving": c.get("improve_n_improving"),
                            "improve_n_sub_time_limit": c.get("improve_n_sub_time_limit"),
                            "improve_size_min": c.get("improve_size_min"),
                            "improve_size_median": c.get("improve_size_median"),
                            "improve_size_max": c.get("improve_size_max"),
                            "improve_n_restored": c.get("improve_n_restored"),
                            "repair_budget_exhausted": c.get("repair_budget_exhausted"),
                            "time_limit": tl})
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
        rec["times_unreliable"] = rec[f"{base}_overlap"] or rec[f"{other}_overlap"]
        out.append(rec)
    return out


def _median(values):
    values = sorted(v for v in values if v is not None)
    return values[len(values) // 2] if values else None


def improve_summary(recs: list[dict], o: str = "improve") -> None:
    """Misure del passo di miglioramento (I6 di repair-improvement.md) sulle istanze di una cartella."""
    def f(v, spec=".2f"):
        return "-" if v is None else format(v, spec)
    ran = [r for r in recs if r["improve_ran"]]
    statuses = {}
    for r in recs:
        if r["improve_ran"]:
            statuses[r["improve_status"]] = statuses.get(r["improve_status"], 0) + 1
    empty = sum(1 for r in recs if r["improve_ran"] is False)
    print(f"passo: con modello {len(ran)}, senza modello (zona vuota) {empty}, "
          f"non partito {sum(1 for r in recs if r['improve_ran'] is None)}, su {len(recs)}; stati {statuses}")
    gains = [r["improve_gain"] for r in ran if r["improve_gain"] is not None]
    if gains:
        start = "sul repair elastico da solo" if o == "improve" else "sulla soluzione del repair senza obiettivo"
        print(f"guadagno del passo {start} (% del costo): mediana {f(_median(gains))}, massimo "
              f"{f(max(gains))}, nullo in {sum(1 for g in gains if g <= 1e-9)}")
    # con il repair senza obiettivo (metodo finale) la partenza è peggiore del run elastico da solo: il controllo non vale
    check = [r for r in ran if r["elastic_alone_UB"] is not None and r["improve_obj_start"] is not None]
    if check and o == "improve":
        diff = sum(1 for r in check
                   if abs(r["elastic_alone_UB"] - r["improve_obj_start"]) > 1e-6 * max(1, abs(r["elastic_alone_UB"])))
        print(f"partenza del passo = costo del run elastico da solo: {len(check) - diff} su {len(check)}")
    times = [r["improve_time"] for r in ran]
    print(f"tempo del passo (s): mediana {f(_median(times), '.1f')}, massimo {f(max(times) if times else None, '.1f')}; "
          f"soluzione migliore trovata dopo (mediana) {f(_median([r['improve_time_to_best'] for r in ran]), '.1f')} s; "
          f"zona mediana {f(_median([r['improve_zone_entities'] for r in ran]), '.0f')} entità")
    last_first = [r["repair_last_first_solution_time"] for r in ran]
    last_res = [r["repair_last_resolution_time"] for r in ran]
    if any(v is not None for v in last_res):
        print(f"ultimo repair model: prima soluzione dopo (mediana) {f(_median(last_first), '.1f')} s, risoluzione "
              f"(mediana) {f(_median(last_res), '.1f')} s; somma delle risoluzioni "
              f"{sum(v for v in last_res if v is not None):.0f} s, somma fino alla prima soluzione "
              f"{sum(v for v in last_first if v is not None):.0f} s")
    print(f"unità scese in totale {sum(r['improve_units_down'] or 0 for r in ran):.0f}, mosse "
          f"{sum(r['improve_units_moved'] or 0 for r in ran):.0f}; attivazioni chiuse "
          f"{sum(r['improve_activations_closed'] or 0 for r in ran)}, aperte "
          f"{sum(r['improve_activations_opened'] or 0 for r in ran)}")
    b = base_of(o)
    both = [r for r in recs if r[f"{b}_feasible"] and r[f"{o}_feasible"]]
    worse = sum(1 for r in both if r[f"{o}_gamma"] > r[f"{b}_gamma"] + 1e-12)
    better = sum(1 for r in both if r[f"{o}_gamma"] < r[f"{b}_gamma"] - 1e-12)
    what = "del passo" if o not in STEP_VARIANTS else f"del {LABEL[o]}"
    against = "del repair attuale" if b == "global" else f"del {BASE_LABEL[b]}"
    print(f"dove sono ammissibili entrambi ({len(both)}): Γ_H {what} peggiore {against} in {worse}, "
          f"migliore in {better}, uguale in {len(both) - worse - better}")
    if o in STEP_VARIANTS:
        window_summary(recs, o)


def window_summary(recs: list[dict], o: str = "window") -> None:
    """Misure del passo a finestre (W5 di improvement-neighbourhoods.md) e tempi contro il passo a zona (Task 11)."""
    def f(v, spec=".1f"):
        return "-" if v is None else format(v, spec)
    b = base_of(o)
    ran = [r for r in recs if r["improve_ran"]]
    stops = {}
    for r in ran:
        stops[r["improve_stop_reason"]] = stops.get(r["improve_stop_reason"], 0) + 1
    win = [r for r in ran if r["improve_stop_reason"] != "zone_optimal"]
    print(f"arresto del passo: {stops}; con finestre dopo la zona intera {len(win)}: giri (mediana) "
          f"{f(_median([r['improve_n_passes'] for r in win]), '.0f')}, finestre (mediana) "
          f"{f(_median([r['improve_n_subproblems'] for r in win]), '.0f')}, che migliorano (mediana) "
          f"{f(_median([r['improve_n_improving'] for r in win]), '.0f')}, al limite di 10t* (mediana) "
          f"{f(_median([r['improve_n_sub_time_limit'] for r in win]), '.0f')}, dimensione mediana "
          f"{f(_median([r['improve_size_median'] for r in win]), '.0f')}; finestre tornate indietro "
          f"{sum(r['improve_n_restored'] or 0 for r in recs)}")
    bt = [r["base_improve_time"] for r in recs if r["base_improve_time"] is not None]
    ot = [r["improve_time"] for r in ran]
    print(f"tempo del passo (s): {LABEL[o]} somma {sum(ot):.0f}, massimo {f(max(ot) if ot else None)}; "
          f"{BASE_LABEL[b]} somma {sum(bt):.0f}, massimo {f(max(bt) if bt else None)}")
    print(f"t^H oltre il time limit: {BASE_LABEL[b]} {sum(1 for r in recs if r[f'{b}_t_h'] and r[f'{b}_t_h'] > r['time_limit'])}, "
          f"{LABEL[o]} {sum(1 for r in recs if r[f'{o}_t_h'] and r[f'{o}_t_h'] > r['time_limit'])}; budget del repair "
          f"finito ({LABEL[o]}) {sum(1 for r in recs if r['repair_budget_exhausted'])}; "
          f"t^H somma {BASE_LABEL[b]} {sum(r[f'{b}_t_h'] or 0 for r in recs):.0f} s, "
          f"{LABEL[o]} {sum(r[f'{o}_t_h'] or 0 for r in recs):.0f} s (solo run riusciti)")


def decide(recs: list[dict], other: str = "components") -> tuple[str, list[str]]:
    lines = []
    name_o = LABEL[other]
    base = base_of(other)
    name_b = BASE_LABEL[base]
    crit = [("vittorie D1", "win"), ("buone soluzioni", "good"), ("ammissibili", "feasible")]
    for name, key in crit:
        a = sum(1 for r in recs if r[f"{base}_{key}"])
        b = sum(1 for r in recs if r[f"{other}_{key}"])
        lines.append(f"{name}: {name_b} {a}, {name_o} {b}")
        if abs(a - b) > tie_threshold(len(recs)):
            return (name_b if a > b else name_o), lines
    tg = sorted(r[f"{base}_t_h"] for r in recs if r[f"{base}_t_h"] is not None)
    tc = sorted(r[f"{other}_t_h"] for r in recs if r[f"{other}_t_h"] is not None)
    lines.append(f"tempo: a parità sui tre criteri; t^H mediano {name_b} {tg[len(tg) // 2] if tg else '-'}, "
                 f"{name_o} {tc[len(tc) // 2] if tc else '-'} (il tempo decide solo se netto: lo valuta il leader)")
    default = "il repair attuale" if base == "global" else f"il {name_b}"
    return f"pari sui criteri 1–3 (di default {default})", lines


def main():
    parser = argparse.ArgumentParser(description="Confronto tra il repair attuale e un repair alternativo (Task 4 di "
                                                 "repair-components.md e di repair-elastic.md)")
    parser.add_argument("folders", nargs="+", help="cartelle con results.jsonl (ed eventualmente incumbents.csv)")
    parser.add_argument("--other", default="components", choices=OTHERS,
                        help="repair da confrontare con quello attuale (default: components)")
    parser.add_argument("--csv", default=None, help="scrive anche la tabella per istanza in questo file CSV")
    args = parser.parse_args()
    o = args.other
    base = base_of(o)
    short = {"components": "comp", "elastic": "elast", "improve": "passo", "final": "finale", "window": "fin"}[o]
    sb_ = SHORT[base]

    def f(v, spec=".3f"):
        return "-" if v is None else format(v, spec)

    all_recs = []
    for folder in args.folders:
        recs = compare_folder(folder, o)
        all_recs += recs
        print(f"== {folder}: {len(recs)} istanze con entrambi i repair")
        last_col = {"components": "componenti",
                    "elastic": "repair model (att → elast) | modelli elastici | Σ τ al 1° giro",
                    "improve": "passo: stato | guadagno % | zona (entità) | tempo s | unità scese | attivazioni chiuse/aperte",
                    "final": "passo: stato | guadagno % | zona (entità) | tempo s | unità scese | attivazioni chiuse/aperte",
                    "window": "passo: arresto | guadagno % | zona (entità) | tempo s (zona → fin) | giri | finestre "
                              "(migliorano, al limite) | dimensione mediana"}[o]
        print(f"q | offset | rilasciati ({sb_} → {short}) | ammissibile | Γ_H ({sb_} → {short}) | buona | Γ_F(t^H) | t^H s | D1 | "
              f"{last_col} | tempi non affidabili")
        for r in sorted(recs, key=lambda r: (r["q"] or 0, str(r["offset_set"]))):
            if o == "components":
                extra = f"{r['n_components']}"
            elif o in STEP_VARIANTS:
                state = r["improve_stop_reason"] if r["improve_ran"] else ("senza modello" if r["improve_ran"] is False else "-")
                extra = (f"{state} | {f(r['improve_gain'], '.2f')} | {r['improve_zone_entities']} | "
                         f"{f(r['base_improve_time'], '.1f')} → {f(r['improve_time'], '.1f')} | {r['improve_n_passes']} | "
                         f"{r['improve_n_subproblems']} ({r['improve_n_improving']}, {r['improve_n_sub_time_limit']}) | "
                         f"{r['improve_size_median']}")
            elif o in WITH_STEP:
                state = r["improve_status"] if r["improve_ran"] else ("senza modello" if r["improve_ran"] is False else "-")
                extra = (f"{state} | {f(r['improve_gain'], '.2f')} | {r['improve_zone_entities']} | "
                         f"{f(r['improve_time'], '.1f')} | {f(r['improve_units_down'], '.0f')} | "
                         f"{r['improve_activations_closed']}/{r['improve_activations_opened']}")
            else:
                extra = (f"{r['global_n_repair_models']} → {r['elastic_n_repair_models']} | {r['elastic_n_elastic']} | "
                         f"{f(r['elastic_first_sum_tau'], '.0f')}")
            print(f"{r['q']} | {r['offset_set']} | {r[f'{base}_released']} → {r[f'{o}_released']} | "
                  f"{r[f'{base}_feasible']} → {r[f'{o}_feasible']} | {f(r[f'{base}_gamma'])} → {f(r[f'{o}_gamma'])} | "
                  f"{r[f'{base}_good']} → {r[f'{o}_good']} | {f(r[f'{base}_gamma_F_tH'])} → {f(r[f'{o}_gamma_F_tH'])} | "
                  f"{f(r[f'{base}_t_h'], '.0f')} → {f(r[f'{o}_t_h'], '.0f')} | {r[f'{base}_win']} → {r[f'{o}_win']} | "
                  f"{extra} | {'sì' if r['times_unreliable'] else ''}")
        fewer = sum(1 for r in recs if r[f"{base}_released"] is not None and r[f"{o}_released"] is not None
                    and r[f"{o}_released"] < r[f"{base}_released"])
        same = sum(1 for r in recs if r[f"{base}_released"] is not None and r[f"{o}_released"] == r[f"{base}_released"])
        if o in STEP_VARIANTS:
            # stesso repair nei due run (a parte il budget): i rilasci devono coincidere
            print(f"rilasci uguali al {BASE_LABEL[base]} in {same}, meno in {fewer}, su {len(recs)}")
        else:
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
        if o in WITH_STEP and recs:
            improve_summary(recs, o)
        for m, name in ((base, BASE_LABEL[base]), (o, LABEL[o])):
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
        if o in STEP_VARIANTS and any(r["block"] for r in recs):
            # criterio per blocco della campagna (Task 11 di improvement-neighbourhoods.md)
            for blk in sorted({r["block"] for r in recs if r["block"]}):
                sub = [r for r in recs if r["block"] == blk]
                choice_b, lines_b = decide(sub, o)
                print(f"  blocco {blk}, {len(sub)} istanze: " + "; ".join(lines_b) + f" -> {choice_b}")
        if o in WITH_STEP and any(r["merge_feasible"] for r in recs):
            # nel CFL il passo gira anche senza repair (I4): i due casi anche separati
            for label, sub in (("con repair", [r for r in recs if not r["merge_feasible"]]),
                               ("senza repair (soluzione unita ammissibile)", [r for r in recs if r["merge_feasible"]])):
                if sub:
                    choice_s, lines_s = decide(sub, o)
                    print(f"  {label}, {len(sub)} istanze: " + "; ".join(lines_s) + f" -> {choice_s}")
        if sb.count(False):
            same_recs = [r for r in recs if r["same_before_repair"]]
            choice2, lines2 = decide(same_recs, o)
            print(f"  solo le {len(same_recs)} istanze con le fasi prima del repair uguali: "
                  + "; ".join(lines2) + f" -> {choice2}")
        reliable = [r for r in recs if not r["times_unreliable"]]
        if len(reliable) < len(recs):
            print(f"  senza le {len(recs) - len(reliable)} istanze con tempi non affidabili: vittorie D1 {BASE_LABEL[base]} "
                  f"{sum(r[f'{base}_win'] for r in reliable)}, {LABEL[o]} {sum(r[f'{o}_win'] for r in reliable)} "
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
