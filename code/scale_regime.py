"""
Prova di scala a parità di tempo (Task 11 di workflow/specs/scale-test.md): sonda e campagna con il flusso D10
(caps/general/regime.py): fase 0 per fissare le opzioni, euristica, modello completo da capo con max(t_H, 1800) s,
costruzione compresa. Ogni run gira in un processo figlio; i run si alternano tra i problemi (CPA, SS-CFL, MS-CFL), così
il regime di tutti e tre si vede presto. Rilanciando riprende dai run non ancora fatti.

    python code/scale_regime.py --probe                          # sonda, primo passaggio (Task 11.5)
    python code/scale_regime.py --probe --q cpa=100 ss=144       # secondo passaggio: solo le taglie date (Task 11.6)
    python code/scale_regime.py                                  # campagna (Task 11.7), taglie in CAMPAIGN_Q
    python code/scale_regime.py --problems cpa sd                # solo alcuni problemi
    python code/scale_regime.py --probe --variant lowcap         # varianti del Task 12 (cartelle a parte)

Varianti (Task 12): "lowcap" capacità più bassa (CPA: nodi interni in {4, 5} e domanda per coppia in [3, 7], bilanciata
per blocco; CFL: r = 2) con gli M* di sempre; "lowcap_lowm" la stessa capacità con M* più basso (regola p90 <= 2 s sulle
curve degli stress test della macchina nuova) e blocchi di M* entità; "lowm" solo M* più basso. "het" (Task 12.3, solo
CPA): domanda per coppia in [1, 9] e capacità dei nodi interni in {4, 5}, entrambe bilanciate, M* dallo stress test
`cpa_het` (HET_PAIRS).

Istanze: blocco base della campagna A di ogni problema (M*, k, capacità), offset estratti per linea di confine da un
insieme (un insieme con un solo valore dà l'offset uniforme), griglia allargata con gli offset negativi (D8: blocchi
sempre n0 x n0, come nello stress test). Metodo finale: average linkage con M* dentro le unioni, repair elastico senza
obiettivo con budget 1800 s, passo a finestre fisse M*.
"""
import argparse
import json
import math
import os
from dataclasses import replace
from itertools import zip_longest

import main as cpa
import main_cfl as cfl
from caps.cfl.scalability.cfl_runner import CFL_Runner
from caps.general.regime import BASE_TIME, PHASE0_TIME_LIMIT, run_regime_isolated
from caps.mcpa.scalability.mcpa_runner import MCPA_Runner
from stress_test import CPA_HET as HET_CAPACITY, MACHINE, THREADS, check_license, save_machine_info
from utils.grid_utils import blocks_per_side

PROBLEMS = ("cpa", "ss", "sd")      # ordine dell'alternanza

# insiemi di offset (decisione del leader del 18/12/2026); nel CFL nuovi offset, solo per questo task
OFFSET_SETS = {
    "cpa": [(-1,), (-1, 0), (-1, 0, 1), (-1, 0, 1, 2), (0,), (0, 1), (0, 1, 2), (1,), (1, 2), (2,)],
    "cfl": [(-8,), (-8, -4), (-8, -4, 0), (-8, -4, 0, 4), (-4,), (-4, 0), (-4, 0, 4), (0,), (0, 4), (4,)],
}

# sonda (Task 11.5): taglie candidate, insieme più separato e {0}, un seed; taglie crescenti dentro ogni problema
PROBE_Q = {"cpa": [81, 121, 169], "ss": [121, 169, 225], "sd": [49, 81, 121]}
PROBE_SETS = {"cpa": [(-1,), (0,)], "cfl": [(-8,), (0,)]}
PROBE_SEEDS = range(1)

# campagna (Task 11.7): due taglie per problema, scelte dal leader dopo la sonda
CAMPAIGN_Q = {"cpa": None, "ss": None, "sd": None}
CAMPAIGN_SEEDS = range(3)

# varianti (Task 12, decisione del leader del 21/12/2026). M* basso: la taglia più grande prima della prima con p90 del
# tempo del modello completo oltre 2 s, sulle curve degli stress test della macchina nuova (CPA c = 5, CFL r = 3); nel CPA
# in coppie (M* in agenti = coppie * domanda media), nei CFL in clienti. I blocchi hanno M* entità alla stessa densità
LOW_M = {"cpa": 115, "ss": 125, "sd": 275}
LOW_CAPACITY = {"cpa": dict(resources_capacity=4, capacity_max=5, demand_min=3, demand_max=7),
                "cfl": dict(capacity_ratio=2.0)}
VARIANTS = {"lowcap": dict(low_capacity=True, low_m=False),
            "lowcap_lowm": dict(low_capacity=True, low_m=True),
            "lowm": dict(low_capacity=False, low_m=True),
            "het": dict(low_capacity=True, low_m=True)}
# CPA eterogeneo (Task 12.3, decisione del leader del 24/12/2026), solo CPA (i CFL hanno già domanda e capacità
# eterogenee con il generatore di Cornuéjols): domanda per coppia in [1, 9] bilanciata per blocco, capacità dei nodi
# interni in {4, 5} bilanciata (stress_test.CPA_HET); M* in coppie con la regola dei 10 s (taglia più grande prima
# della prima con un blocco oltre 10 s) sullo stress test `cpa_het` (110: a 115 coppie un blocco arriva a 11,7 s;
# deciso dal leader il 24/12/2026). Non cambiarlo dopo il primo lancio: la cartella della variante non contiene M*
HET_PAIRS = 110
# sonda delle varianti: una taglia per problema, con circa le stesse entità in tutto (M* di sempre: taglie già provate
# nella sonda del Task 11, il gradino sotto la più grande per CPA e SS-CFL, la più grande per MS-CFL; M* basso: q con
# circa le stesse entità)
VARIANT_PROBE_Q = {"lowcap": {"cpa": [361], "ss": [441], "sd": [169]},
                   "lowcap_lowm": {"cpa": [441], "ss": [529], "sd": [256]},
                   "lowm": {"cpa": [441], "ss": [529], "sd": [256]},
                   "het": {"cpa": None, "ss": None, "sd": None}}      # taglie con --q, dopo lo stress test
HET_PROBLEMS = ("cpa",)     # problemi della variante "het"

NODEFILE_GB = cpa.SCALE_NODEFILE_GB     # come nei lotti di scala: oltre questa soglia i nodi dell'albero vanno su disco


def out_dir(problem: str, probe: bool, root: str = "results", variant: str | None = None) -> str:
    base = os.path.join(root, "mcpa") if problem == "cpa" else os.path.join(root, "cfl", problem)
    return os.path.join(base, f"scale_regime{'_probe' if probe else ''}{'_' + variant if variant else ''}_{MACHINE}")


def block_entities(problem: str, variant: str | None = None) -> int:
    """Entità per blocco: coppie OD nel CPA, clienti nei CFL."""
    if variant == "het":
        if problem not in HET_PROBLEMS:
            raise SystemExit(f"variante het: solo {HET_PROBLEMS}")
        if HET_PAIRS is None:
            raise SystemExit("variante het: HET_PAIRS (M* in coppie) si fissa dopo lo stress test cpa_het")
        return HET_PAIRS
    if variant and VARIANTS[variant]["low_m"]:
        return LOW_M[problem]
    return cpa.N_PAIRS_BASE if problem == "cpa" else cfl.M_STAR[problem]


def m_star(problem: str, variant: str | None = None) -> int:
    """M* nell'unità della partizione: agenti nel CPA (coppie per domanda media), clienti nei CFL."""
    if not variant:
        return cpa.M_STAR if problem == "cpa" else cfl.M_STAR[problem]
    n = block_entities(problem, variant)
    if problem != "cpa":
        return n
    if variant == "het":
        d_min, d_max = HET_CAPACITY["demand_range"]
        return n * (d_min + d_max) // 2
    c = LOW_CAPACITY["cpa"] if VARIANTS[variant]["low_capacity"] else dict(demand_min=5, demand_max=5)
    return n * (c["demand_min"] + c["demand_max"]) // 2


def quadrant_side(problem: str, variant: str | None = None) -> int:
    """Lato del blocco n0, alla densità di sempre (CPA: N_PAIRS_BASE coppie su BASE_GRID_SIDE², CFL: DENSITY)."""
    if not variant:
        return cpa.BASE_GRID_SIDE if problem == "cpa" else cfl.quadrant_side(problem)
    if variant == "het":
        # come nella campagna base e nei CFL, il blocco è l'istanza dello stress test a M*: lo stress test del CPA
        # tiene il lato BASE_GRID_SIDE e fa crescere le coppie, quindi la regola dei 10 s vale per blocchi di quel lato
        block_entities(problem, variant)        # controlla problema e HET_PAIRS
        return cpa.BASE_GRID_SIDE
    n = block_entities(problem, variant)
    if problem == "cpa":
        return round(math.sqrt(n * cpa.BASE_GRID_SIDE ** 2 / cpa.N_PAIRS_BASE))
    return math.ceil(math.sqrt(n / cfl.DENSITY))


def variant_params(problem: str, variant: str | None) -> tuple[dict, dict]:
    """(campi delle impostazioni, chiavi in più di family_params) della variante; vuoti senza variante."""
    if not variant:
        return {}, {}
    v, n, m = VARIANTS[variant], block_entities(problem, variant), m_star(problem, variant)
    if problem == "cpa":
        kw, extra = dict(n_pairs_per_quadrant=n, max_cluster_size=m), {"scale_variant": variant}
        if variant == "het":
            c = HET_CAPACITY
            kw.update(resources_capacity=c["resources_capacity"], demand_min=c["demand_range"][0],
                      demand_max=c["demand_range"][1])
            extra.update(capacity_max=c["capacity_max"], capacity_per_node="balanced", demand_per_block="balanced")
        elif v["low_capacity"]:
            c = LOW_CAPACITY["cpa"]
            kw.update(resources_capacity=c["resources_capacity"], demand_min=c["demand_min"], demand_max=c["demand_max"])
            extra.update(capacity_max=c["capacity_max"], demand_per_block="balanced")
        return kw, extra
    kw = dict(n_clients_per_quadrant=n, n_facilities_per_quadrant=cfl._n_facilities(n), max_cluster_size=m)
    if v["low_capacity"]:
        kw.update(LOW_CAPACITY["cfl"])
    return kw, {"scale_variant": variant}


def offset_sets(problem: str, probe: bool) -> list[tuple[int, ...]]:
    key = "cpa" if problem == "cpa" else "cfl"
    return (PROBE_SETS if probe else OFFSET_SETS)[key]


def instance_settings(problem: str, q: int, offset_set: tuple[int, ...], replica: int, variant: str | None = None):
    """
    Un'istanza, costruita come nei lotti con offset casuali per linea (campaign_scale_random di main.py e main_cfl.py):
    offset delle linee estratti da offset_set, lato della griglia m * n0 più le righe libere (D8), metodo finale.
    Con una variante (Task 12) cambiano capacità, domanda (CPA) ed entità per blocco; senza, le istanze del Task 11.
    """
    kw, extra = variant_params(problem, variant)
    n0 = quadrant_side(problem, variant)
    if problem == "cpa":
        rows, cols = cpa.random_boundary_offsets(q, offset_set, replica)
        base = cpa._quadrant_settings(q, 0, replica, **kw)
        method, seeds = cpa.WINDOW_METHOD, cpa._independent_seeds
    else:
        rows, cols = cfl.random_boundary_offsets(q, offset_set, replica)
        base = cfl._quadrant_settings(problem, q, 0, replica, **kw)
        method, seeds = cfl.WINDOW_METHOD, cfl._independent_seeds
    gaps = max(sum(-x for x in rows if x < 0), sum(-x for x in cols if x < 0))
    label = "{" + ", ".join(str(o) for o in offset_set) + "}"
    st = replace(base, grid_side=blocks_per_side(q) * n0 + gaps,
                 family_params={"row_offsets": rows, "col_offsets": cols, "offset_set": label, **extra})
    # metodo finale: finestre fisse M* (nb_max_size del runner) e average linkage con M* dentro le unioni
    st = replace(st, **dict(method, improve_mode="fixed_window", partitioner="average_capped"))
    return seeds([st])[0]


def problem_settings(problem: str, q_list: list[int], probe: bool, variant: str | None = None,
                     seeds=None) -> list:
    """
    Sonda: taglia all'esterno (crescente). Campagna: seed all'esterno, così ogni seed completo copre tutto.
    seeds: indici di replica da fare (default PROBE_SEEDS o CAMPAIGN_SEEDS); la replica entra nel seed derivato, quindi
    i run delle repliche già fatte hanno sempre lo stesso id e la ripresa li salta.
    """
    sets = offset_sets(problem, probe)
    if probe:
        seeds = PROBE_SEEDS if seeds is None else seeds
        return [instance_settings(problem, q, o, s, variant) for q in sorted(q_list) for o in sets for s in seeds]
    seeds = CAMPAIGN_SEEDS if seeds is None else seeds
    return [instance_settings(problem, q, o, s, variant) for s in seeds for q in q_list for o in sets]


def interleave(lists: dict[str, list]) -> list[tuple[str, object]]:
    """Un run per problema a turno, nell'ordine di PROBLEMS; quando un problema finisce si continua con gli altri."""
    out = []
    for group in zip_longest(*[[(p, st) for st in lists[p]] for p in PROBLEMS if p in lists]):
        out.extend(item for item in group if item is not None)
    return out


def check_threads(directory: str, threads: int):
    """I run già presenti nella cartella devono avere lo stesso numero di thread."""
    path = os.path.join(directory, "results.jsonl")
    if os.path.isfile(path):
        with open(path) as f:
            found = {json.loads(line).get("threads") for line in f if line.strip()} - {None}
        if found and found != {threads}:
            raise SystemExit(f"{path} contiene run con thread {sorted(found)}, richiesti {threads}: non si mescolano.")


def save_machine(directory: str, threads: int):
    """machine.json dello stress test, più la RAM totale (Linux)."""
    save_machine_info(directory, threads)
    path = os.path.join(directory, "machine.json")
    with open(path) as f:
        info = json.load(f)
    info["ram_gb"] = None
    if os.path.isfile("/proc/meminfo"):
        with open("/proc/meminfo") as f:
            kb = next((int(line.split()[1]) for line in f if line.startswith("MemTotal")), None)
        info["ram_gb"] = round(kb / 1024 ** 2, 1) if kb else None
    with open(path, "w") as f:
        json.dump(info, f, indent=2)


def killed_sizes(directory: str) -> list[int]:
    """Taglie con un run ucciso (probabile memoria esaurita) già registrato nella cartella."""
    path = os.path.join(directory, "results.jsonl")
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r["n_quadrants"] for r in rows if (r.get("error") or "").startswith("processo del run ucciso")]


def run_batch(items: list[tuple[str, object]], probe: bool, threads: int = THREADS, root: str = "results",
              base_time: float = BASE_TIME, phase0_time_limit: float = PHASE0_TIME_LIMIT,
              nodefile_gb: float | None = NODEFILE_GB, verbose: bool = True, variant: str | None = None) -> None:
    """
    Esegue i run nell'ordine dato, ognuno in un processo figlio. Nella sonda, dopo un run ucciso per memoria le taglie
    uguali o più grandi dello stesso problema si saltano (Task 11.5: se la memoria non basta si scende di taglia).
    root, base_time, phase0_time_limit: diversi dai valori veri solo nelle prove locali. variant: cartelle e M* della
    variante (le istanze in items devono essere della stessa variante).
    """
    dirs = {p: out_dir(p, probe, root, variant) for p in {p for p, _ in items}}
    for p, d in dirs.items():
        check_threads(d, threads)
        save_machine(d, threads)
    limit = {p: min(killed_sizes(d), default=None) for p, d in dirs.items()}
    gurobi_params = {"NodefileStart": nodefile_gb} if nodefile_gb is not None else None
    n = len(items)
    for i, (p, st) in enumerate(items, start=1):
        if probe and limit[p] is not None and st.n_quadrants >= limit[p]:
            print(f"[{p} {i}/{n}]  q={st.n_quadrants} saltata: a q={limit[p]} un run è stato ucciso (memoria)")
            continue
        runner_cls = MCPA_Runner if p == "cpa" else CFL_Runner
        runner_kwargs = dict(out_dir=dirs[p], threads=threads, nb_max_size=m_star(p, variant), verbose=verbose)
        label = f"{p} q={st.n_quadrants} {st.family_params['offset_set']}  {i}/{n}"
        outcome = run_regime_isolated(runner_cls, runner_kwargs, st, label=label, machine=MACHINE, base_time=base_time,
                                      phase0_time_limit=phase0_time_limit, gurobi_params=gurobi_params)
        if outcome == "interrupted":
            raise SystemExit("run interrotto: lotto fermato (alla ripresa il run si rifà)")
        if outcome == "failed":
            limit[p] = min(killed_sizes(dirs[p]), default=None)


def parse_q(values: list[str]) -> dict[str, list[int]]:
    """--q cpa=100,144 ss=196 -> {"cpa": [100, 144], "ss": [196]}"""
    out = {}
    for v in values:
        problem, _, sizes = v.partition("=")
        if problem not in PROBLEMS or not sizes:
            raise SystemExit(f"--q: '{v}' non valido (formato problema=q1,q2, problemi {PROBLEMS})")
        out[problem] = [int(x) for x in sizes.split(",")]
    return out


def parse_seeds(value: str | None) -> list[int] | None:
    """--seeds 3,4 -> [3, 4] (indici di replica, in quest'ordine, senza ripetizioni); None -> seed di default"""
    if value is None:
        return None
    try:
        seeds = [int(x) for x in value.split(",")]
    except ValueError:
        raise SystemExit(f"--seeds: '{value}' non valido (formato s1,s2,..., interi >= 0)")
    if any(s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise SystemExit(f"--seeds: '{value}' non valido (interi >= 0, senza ripetizioni)")
    return seeds


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))    # i percorsi dei risultati sono relativi a code/
    parser = argparse.ArgumentParser(description="Prova di scala a parità di tempo (Task 11)")
    parser.add_argument("--probe", action="store_true", help="sonda (Task 11.5/11.6) invece della campagna")
    parser.add_argument("--problems", nargs="*", default=list(PROBLEMS), help="cpa, ss, sd (default: tutti)")
    parser.add_argument("--q", nargs="*", default=None, help="taglie per problema, es. cpa=100,144 ss=196 (sostituiscono quelle di default)")
    parser.add_argument("--threads", type=int, default=THREADS, help=f"thread di Gurobi (default: {THREADS})")
    parser.add_argument("--variant", choices=list(VARIANTS), default=None,
                        help="variante del Task 12 (default: nessuna, istanze del Task 11)")
    parser.add_argument("--seeds", default=None,
                        help=f"indici di replica, es. 3,4 (default: campagna {list(CAMPAIGN_SEEDS)}, sonda {list(PROBE_SEEDS)})")
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    invalid = [p for p in args.problems if p not in PROBLEMS]
    if invalid:
        parser.error(f"problemi non validi: {invalid}")

    if args.variant:
        q_by_problem = dict(VARIANT_PROBE_Q[args.variant]) if args.probe else {p: None for p in PROBLEMS}
    else:
        q_by_problem = dict(PROBE_Q if args.probe else CAMPAIGN_Q)
    if args.q is not None:
        given = parse_q(args.q)
        q_by_problem = {p: given.get(p) for p in PROBLEMS}     # con --q si fanno solo le taglie date
    problems = [p for p in args.problems if q_by_problem.get(p)]
    if args.variant == "het":
        if set(problems) - set(HET_PROBLEMS):
            raise SystemExit(f"variante het: solo {HET_PROBLEMS}")
        if not problems:
            raise SystemExit("variante het: taglie con --q, es. --q cpa=441")
    if not args.probe and not problems:
        raise SystemExit("taglie della campagna non ancora fissate: CAMPAIGN_Q (dopo la sonda) oppure --q")
    for p in problems:
        bad = [q for q in q_by_problem[p] if blocks_per_side(q) ** 2 != q]
        if bad:
            raise SystemExit(f"{p}: q non quadrati perfetti {bad}")

    check_license()
    items = interleave({p: problem_settings(p, q_by_problem[p], args.probe, args.variant, seeds) for p in problems})
    print(f"{'sonda' if args.probe else 'campagna'}{' ' + args.variant if args.variant else ''}: {len(items)} run, "
          f"problemi {problems}, taglie { {p: q_by_problem[p] for p in problems} }, "
          f"seed {seeds if seeds is not None else list(PROBE_SEEDS if args.probe else CAMPAIGN_SEEDS)}, "
          f"{args.threads} thread", flush=True)
    run_batch(items, args.probe, threads=args.threads, variant=args.variant)
    print("\nLotto concluso.")
