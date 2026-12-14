import argparse
import hashlib
import json
import os
import random
from dataclasses import replace

from caps.mcpa.scalability.mcpa_runner import MCPA_Runner, MCPA_Instance_Settings
from caps.mcpa.scalability.mcpa_stress_test import run_mcpa_stress_test
from utils import implementation
from utils.grid_utils import blocks_per_side


# ----- parametri fissi (dallo stress test) -----
BASE_GRID_SIDE = 20         # lato di un quadrante n0
N_PAIRS_BASE = 140          # |E_q*|: coppie OD per quadrante a densità rho = 1
M_STAR = 700                # M* = 5 * |E_q*|
K = 10
SEEDS = range(5)            # indici di replica: il seed vero di ogni istanza è derivato da parametri + replica (_independent_seeds)
THREADS = 12

OFFSETS = [-1, 0, 1, 2, 3, 5]
Q_ALL = [2, 4, 6, 9]
Q_REDUCED = [4, 9]          # per gli sweep su M e k delle ablazioni

OUT_A = "results/mcpa/campaign_A"
OUT_B = "results/mcpa/campaign_B"
OUT_TUNING = "results/mcpa/tuning"
OUT_STRESS = "results/mcpa/stress_test_c3"

# ----- stress test (c = 3, la capacità più stretta della campagna) -----
# con STRESS_DONE = False il Run esegue solo lo stress test e si ferma; scelto M* dai grafici, aggiornare N_PAIRS_BASE / M_STAR
# e impostare STRESS_DONE = True
STRESS_DONE = True

# ----- similarità -----
# 1) con TUNING_DONE = False il Run esegue solo la taratura, stampa l'analisi e si ferma
# 2) scelta la variante, impostare qui SIMILARITY e TUNING_DONE = True: il Run lancia le campagne vere
TUNING_DONE = True
SIMILARITY = dict(sim_weighting="exponential", sim_beta=1.0, resource_weights="linear")

TUNING_VARIANTS = [dict(sim_weighting=w, sim_beta=b, resource_weights=r)
                   for w, b in (("uniform", None), ("exponential", 0.5), ("exponential", 1.0))
                   for r in ("uniform", "linear")]
TUNING_REPLICAS = range(100, 103)   # indici di replica diversi da quelli delle campagne: istanze indipendenti
TUNING_OFFSETS = [0, 1, 2, 3]
TUNING_Q = [4, 6]

# taratura della similarità su istanze piccole (copie in scala del blocco A1): stessa densità di coppie per nodo
# (N_PAIRS_BASE / BASE_GRID_SIDE^2), quadranti di lato 10 e M = massa di un quadrante; il globale chiude all'ottimo,
# quindi si possono usare molte istanze. Tutte le varianti girano sulle stesse istanze (il seed non dipende dalla similarità)
TUNING_SMALL_GRID_SIDE = 10
TUNING_SMALL_N_PAIRS = round(N_PAIRS_BASE * TUNING_SMALL_GRID_SIDE ** 2 / BASE_GRID_SIDE ** 2)   # 38 coppie per quadrante
TUNING_SMALL_M = 5 * TUNING_SMALL_N_PAIRS                                                      # 190 agenti
TUNING_SMALL_OFFSETS = [0, 1, 2]                    # 0, 0.1, 0.2 del lato del quadrante (campagna: da -0.05 a 0.25)
TUNING_SMALL_REPLICAS = range(1000, 1042)           # 2 q x 3 offset x 42 repliche = 252 istanze
OUT_TUNING_SIMILARITY = "results/mcpa/tuning_similarity"

# ----- prova di scala (workflow/specs/scale-test.md, Task 4) -----
# blocco base della campagna A (c = 5, rho = 1, M*, k) con molti più blocchi; con offset negativo la griglia si allarga
# (D8), così ogni blocco resta BASE_GRID_SIDE x BASE_GRID_SIDE. Similarità con l'indice inverso (identica, più veloce)
SCALE_Q = [25, 49, 81]
SCALE_OFFSETS = [-1, 0, 1]
SCALE_SEEDS = range(3)
OUT_SCALE = "results/mcpa/scale_test"
SCALE_NODEFILE_GB = 10      # soglia di Gurobi (NodefileStart) per spostare su disco i nodi dell'albero

# offset casuali per linea (Task 6c): ognuna delle m - 1 linee di confine orizzontali e delle m - 1 verticali prende un
# offset estratto con la stessa probabilità dall'insieme del lotto; i blocchi accoppiati formano gruppi rettangolari di
# dimensione casuale. Griglia allargata di una riga per ogni linea libera (D8): blocchi sempre BASE_GRID_SIDE x
# BASE_GRID_SIDE. L'insieme {0, 1} e {0, 1, 2} restano per dopo (decisione del leader del 29/11/2026)
RANDOM_OFFSET_SETS = [(-1, 0), (-1, 0, 1)]
RANDOM_Q = [25, 49, 81]
RANDOM_SEEDS = range(3)
OUT_SCALE_RANDOM = "results/mcpa/scale_random"

# secondo asse della prova di scala (Task 6b, sospeso il 29/11/2026: sostituito dagli offset casuali), due lotti:
# - gruppi: una riga e una colonna libere ogni GROUPS_SIZE blocchi, confini in comune (offset interno) dentro il gruppo,
#   quindi gruppi indipendenti di GROUPS_SIZE x GROUPS_SIZE blocchi accoppiati; griglia allargata come in D8
# - capacità: nodi interni con capacità intera uniforme in [5, CAP56_MAX], stesse istanze (stesse coppie OD) di
#   campaign_scale() con offset 0 e 1
GROUPS_Q = [81]
GROUPS_SIZE = 3
GROUPS_INNER_OFFSETS = [0, 1]
GROUPS_SEEDS = range(1)
OUT_SCALE_GROUPS = "results/mcpa/scale_groups"
CAP56_MAX = 6
CAP56_OFFSETS = [0, 1]
OUT_SCALE_CAP56 = "results/mcpa/scale_cap56"


def _quadrant_settings(q: int, offset: int, seed: int, **kw) -> MCPA_Instance_Settings:
    grid_side = 2 * BASE_GRID_SIDE if q <= 4 else 3 * BASE_GRID_SIDE
    params = dict(grid_side=grid_side, n_quadrants=q, n_pairs_per_quadrant=N_PAIRS_BASE, resources_capacity=5,
                  offset=offset, seed=seed, max_cluster_size=M_STAR, k=K, **SIMILARITY)
    params.update(kw)
    return MCPA_Instance_Settings(**params)


def _independent_seeds(settings_list: list[MCPA_Instance_Settings]) -> list[MCPA_Instance_Settings]:
    """
    Nelle liste il campo seed contiene l'indice di replica; qui viene sostituito con un seed derivato da tutti i parametri
    dell'istanza + replica, così istanze diverse non condividono la sequenza casuale (deterministico: rilanciando si ottengono
    gli stessi seed, quindi la ripresa di una campagna funziona).
    """
    out = []
    for st in settings_list:
        key = {k: v for k, v in st.instance_dict().items() if k != "seed"}
        key["replica"] = st.seed
        seed = int(hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest(), 16) % (2 ** 31)
        out.append(replace(st, seed=seed))
    return out


def campaign_A_base() -> list[MCPA_Instance_Settings]:
    # A1: c = 5, b = 5, rho = 1  ->  6 offset x 4 q x 5 seed = 120
    return _independent_seeds([_quadrant_settings(q, o, s) for q in Q_ALL for o in OFFSETS for s in SEEDS])


def campaign_A() -> list[MCPA_Instance_Settings]:
    settings = []
    for q in Q_ALL:
        for o in OFFSETS:
            for s in SEEDS:
                settings += [_quadrant_settings(q, o, s, resources_capacity=c) for c in (4, 6)]          # A2 capacità: 240
                settings.append(_quadrant_settings(q, o, s, demand_min=1, demand_max=9))                # A3 domanda: 120
                settings += [_quadrant_settings(q, o, s, n_pairs_per_quadrant=round(rho * N_PAIRS_BASE))
                             for rho in (0.95, 1.05)]                                                     # A4 densità: 240
    return campaign_A_base() + _independent_seeds(settings)   # 720 istanze


def campaign_B() -> list[MCPA_Instance_Settings]:
    # stesse masse totali di A con q = 4 e q = 9 a rho = 1, stessa densità per area
    sizes = [(2 * BASE_GRID_SIDE, 4 * N_PAIRS_BASE), (49, 6 * N_PAIRS_BASE)]
    settings = []
    for grid_side, n_pairs in sizes:
        for s in SEEDS:
            base = dict(grid_side=grid_side, n_quadrants=1, n_pairs_per_quadrant=n_pairs, resources_capacity=5, offset=0,
                        seed=s, max_cluster_size=M_STAR, k=K, **SIMILARITY)

            # B1 lunghezza degli spostamenti x capacità omogenea/eterogenea: 3 x 2 x 2 dimensioni x 5 seed = 60
            for L in ({"L_min": 2, "L_max": 6}, {"L_min": 6, "L_max": 14}, {}):
                for delta in (0, 2):
                    settings.append(MCPA_Instance_Settings(**base, family="uniform", family_params=L, capacity_delta=delta))

            # B2 hotspot: 2 x 2 x 2 x 2 dimensioni x 5 seed = 80
            for h in (4, 8):
                for sigma in (2, 4):
                    for noise in (0.0, 0.3):
                        settings.append(MCPA_Instance_Settings(**base, family="hotspots",
                                                               family_params={"n_hotspots": h, "sigma": sigma, "noise": noise}))

            # B3 colli di bottiglia (spostamenti medi): 6 varianti x 2 dimensioni x 5 seed = 60
            medium = {"L_min": 6, "L_max": 14}
            for p in (0.1, 0.2, 0.3):
                settings.append(MCPA_Instance_Settings(**base, family="uniform", family_params=medium,
                                                       remove_rnd_nodes_flag=True, remove_percentage=p))
            for gates in (1, 3):
                settings.append(MCPA_Instance_Settings(**base, family="uniform",
                                                       family_params={**medium, "obstacles": "walls", "n_gates": gates}))
            settings.append(MCPA_Instance_Settings(**base, family="uniform", family_params={**medium, "obstacles": "blocks"}))
    return _independent_seeds(settings)   # 200 istanze


def scale_grid_side(q: int, offset: int) -> int:
    """D8: lato m * n0, più |offset| righe tra blocchi adiacenti se l'offset è negativo (blocchi sempre n0 x n0)."""
    if blocks_per_side(q) ** 2 != q:
        raise ValueError(f"q = {q} non è un quadrato perfetto: la griglia avrebbe blocchi vuoti")
    m = blocks_per_side(q)
    return m * BASE_GRID_SIDE + (m - 1) * abs(offset) if offset < 0 else m * BASE_GRID_SIDE


def campaign_scale() -> list[MCPA_Instance_Settings]:
    # 3 q x 3 offset x 3 seed = 27 istanze; seed all'esterno, così ogni seed completo copre già tutte le configurazioni
    settings = [replace(_quadrant_settings(q, o, s), grid_side=scale_grid_side(q, o))
                for s in SCALE_SEEDS for q in SCALE_Q for o in SCALE_OFFSETS]
    return _independent_seeds(settings)


def block_label_scale(st: MCPA_Instance_Settings) -> str:
    return f"scale q={st.n_quadrants} offset={st.offset}"


def group_boundary_offsets(q: int, group_size: int, inner_offset: int) -> list[int]:
    """Offset dei m - 1 confini (uguali per righe e colonne): -1 tra un gruppo e l'altro, inner_offset dentro il gruppo."""
    m = blocks_per_side(q)
    if m ** 2 != q or m % group_size != 0:
        raise ValueError(f"q = {q}: servono m x m blocchi con m multiplo di {group_size}")
    return [-1 if (i + 1) % group_size == 0 else inner_offset for i in range(m - 1)]


def campaign_scale_groups() -> list[MCPA_Instance_Settings]:
    # q x offset interno x seed; offset = offset interno (per l'analisi), i confini veri sono in family_params
    settings = []
    for s in GROUPS_SEEDS:
        for q in GROUPS_Q:
            for o in GROUPS_INNER_OFFSETS:
                offsets = group_boundary_offsets(q, GROUPS_SIZE, o)
                # D8: le righe libere si aggiungono alla griglia, così ogni blocco resta BASE_GRID_SIDE x BASE_GRID_SIDE
                grid_side = blocks_per_side(q) * BASE_GRID_SIDE + sum(-x for x in offsets if x < 0)
                settings.append(replace(_quadrant_settings(q, o, s), grid_side=grid_side,
                                        family_params={"row_offsets": offsets, "col_offsets": offsets}))
    return _independent_seeds(settings)


def block_label_groups(st: MCPA_Instance_Settings) -> str:
    return f"scale gruppi {GROUPS_SIZE}x{GROUPS_SIZE} q={st.n_quadrants} offset interno={st.offset}"


def campaign_scale_cap56() -> list[MCPA_Instance_Settings]:
    # le istanze di campaign_scale() con offset 0 e 1, già con il loro seed: si aggiunge solo capacity_max, quindi le
    # coppie OD sono le stesse e cambiano solo le capacità dei nodi interni (confronto istanza per istanza)
    return [replace(st, family_params={"capacity_max": CAP56_MAX})
            for st in campaign_scale() if st.offset in CAP56_OFFSETS]


def block_label_cap56(st: MCPA_Instance_Settings) -> str:
    return f"scale capacità [5,{CAP56_MAX}] q={st.n_quadrants} offset={st.offset}"


def random_boundary_offsets(q: int, offset_set: tuple[int, ...], replica: int) -> tuple[list[int], list[int]]:
    """
    Offset delle m - 1 linee di confine orizzontali e delle m - 1 verticali, ciascuno estratto con la stessa probabilità
    da offset_set. Generatore con seed derivato da (q, insieme, replica): le estrazioni sono riproducibili e non
    dipendono dal seed dell'istanza (che a sua volta dipende da queste liste, tramite family_params).
    """
    m = blocks_per_side(q)
    if m ** 2 != q:
        raise ValueError(f"q = {q} non è un quadrato perfetto")
    key = json.dumps({"q": q, "offset_set": list(offset_set), "replica": replica}, sort_keys=True)
    rng = random.Random(int(hashlib.sha1(key.encode()).hexdigest(), 16) % (2 ** 31))
    rows = [rng.choice(offset_set) for _ in range(m - 1)]
    cols = [rng.choice(offset_set) for _ in range(m - 1)]
    return rows, cols


def campaign_scale_random() -> list[MCPA_Instance_Settings]:
    # seed x q x insieme di offset = 3 x 3 x 2 = 18 istanze; seed all'esterno, come in campaign_scale().
    # Il campo offset vale 0 ma non conta: i confini veri sono in family_params (row_offsets, col_offsets);
    # offset_set è l'etichetta del lotto, per l'analisi (--by n_quadrants param_offset_set)
    settings = []
    for s in RANDOM_SEEDS:
        for q in RANDOM_Q:
            for offset_set in RANDOM_OFFSET_SETS:
                rows, cols = random_boundary_offsets(q, offset_set, s)
                gaps = max(sum(-x for x in rows if x < 0), sum(-x for x in cols if x < 0))
                grid_side = blocks_per_side(q) * BASE_GRID_SIDE + gaps   # D8 (la direzione con meno righe libere ha un margine)
                label = "{" + ", ".join(str(o) for o in offset_set) + "}"
                settings.append(replace(_quadrant_settings(q, 0, s), grid_side=grid_side,
                                        family_params={"row_offsets": rows, "col_offsets": cols, "offset_set": label}))
    return _independent_seeds(settings)


def block_label_random(st: MCPA_Instance_Settings) -> str:
    return f"scale offset casuali {st.family_params['offset_set']} q={st.n_quadrants}"


def run_scale(out_dir: str, settings_list: list[MCPA_Instance_Settings], label_fn, run_global: bool = True,
              nb_max_size: float | None = None, nb_target_time: float | None = None) -> None:
    """
    Lotti della prova di scala: similarità veloce e NodefileStart solo qui; le altre campagne restano come sono.
    run_global = False: run "solo euristica" che riusano il modello completo già risolto nella stessa cartella; se per
    un'istanza manca il run di riferimento ci si ferma prima di iniziare (altrimenti il runner scriverebbe una riga di
    errore, che alla ripresa verrebbe saltata).
    """
    import gurobipy as gp
    # nb_max_size, nb_target_time: solo per il passo a vicinati (workflow/specs/improvement-neighbourhoods.md)
    runner = MCPA_Runner(out_dir, threads=THREADS, nb_max_size=nb_max_size, nb_target_time=nb_target_time)
    if not run_global:
        # serve un run di riferimento senza errori e con il file d'istanza salvato
        def usable(instance_id):
            ref = runner.global_references.get(instance_id)
            return (ref is not None and not ref.get("error") and not ref.get("global_error")
                    and os.path.isfile(os.path.join(runner.instances_dir, f"{instance_id}.json.gz")))
        missing = [st.instance_id for st in settings_list if not usable(st.instance_id)]
        if missing:
            raise SystemExit(f"{out_dir}: manca un run di riferimento utilizzabile (con il modello completo, senza errori e "
                             f"con il file d'istanza) per {len(missing)} istanze (per esempio {missing[0]}): finire prima "
                             f"la campagna di riferimento")
    implementation.configure(fast_similarity=True)
    # oltre SCALE_NODEFILE_GB di memoria per i nodi dell'albero Gurobi li scrive su disco (nella cartella corrente)
    # invece di esaurire la RAM: a q = 81 il modello completo usava già 13.5 GB dopo 300 s
    gp.setParam("NodefileStart", SCALE_NODEFILE_GB)
    try:
        runner.run_all(settings_list, run_global=run_global, label_fn=label_fn)
    finally:
        gp.setParam("NodefileStart", gp.GRB.INFINITY)
        implementation.configure(fast_similarity=False)


# ----- repair per componenti (workflow/specs/repair-components.md, Task 3) -----
# run "solo euristica" con repair_mode = "components" sulle istanze già risolte: le 18 di scale_random (prova
# principale) e, come controllo, le 3 di scale con offset 0 e primo seed (attesa: una sola componente, risultati
# identici al repair attuale)

def campaign_repair_components_random() -> list[MCPA_Instance_Settings]:
    return [replace(st, repair_mode="components") for st in campaign_scale_random()]


def campaign_repair_components_control() -> list[MCPA_Instance_Settings]:
    first_seed = campaign_scale()[:len(SCALE_Q) * len(SCALE_OFFSETS)]   # campaign_scale() ha il seed all'esterno
    return [replace(st, repair_mode="components") for st in first_seed if st.offset == 0]


def block_label_repair(st: MCPA_Instance_Settings) -> str:
    what = st.family_params.get("offset_set", f"offset={st.offset}")
    return f"repair componenti {what} q={st.n_quadrants}"


# Task 5 di workflow/specs/repair-components.md (decisione del leader del 01/12/2026): le 120 istanze della campagna A1,
# solo euristica con repair_mode = "components", nella cartella della campagna A (come le ablazioni) e con le stesse
# impostazioni dei run della campagna (similarità nella versione completa, nessun NodefileStart)

def campaign_repair_components_A1() -> list[MCPA_Instance_Settings]:
    return [replace(st, repair_mode="components") for st in campaign_A_base()]


def run_repair_components_A1() -> None:
    runner = MCPA_Runner(OUT_A, threads=THREADS)
    settings_list = campaign_repair_components_A1()
    # serve un run di riferimento senza errori e con il file d'istanza salvato (come in run_scale): altrimenti il runner
    # scriverebbe una riga di errore, che alla ripresa verrebbe saltata
    def usable(instance_id):
        ref = runner.global_references.get(instance_id)
        return (ref is not None and not ref.get("error") and not ref.get("global_error")
                and os.path.isfile(os.path.join(runner.instances_dir, f"{instance_id}.json.gz")))
    missing = [st.instance_id for st in settings_list if not usable(st.instance_id)]
    if missing:
        raise SystemExit(f"{OUT_A}: manca un run di riferimento utilizzabile per {len(missing)} istanze "
                         f"(per esempio {missing[0]})")
    runner.run_all(settings_list, run_global=False, label_fn=lambda st: f"repair componenti {block_label_A(st)} "
                                                                       f"q={st.n_quadrants} offset={st.offset}")


# ----- repair elastico (workflow/specs/repair-elastic.md, Task 2) -----
# run "solo euristica" con repair_mode = "elastic" sulle istanze già risolte: prima le 18 di scale_random (con le
# impostazioni della prova di scala, come i loro run di riferimento), poi le 120 della campagna A1, nella cartella della
# campagna A e con le impostazioni della campagna (similarità nella versione completa, nessun NodefileStart)

def campaign_repair_elastic_random() -> list[MCPA_Instance_Settings]:
    return [replace(st, repair_mode="elastic") for st in campaign_scale_random()]


def campaign_repair_elastic_A1() -> list[MCPA_Instance_Settings]:
    return [replace(st, repair_mode="elastic") for st in campaign_A_base()]


def block_label_repair_elastic(st: MCPA_Instance_Settings) -> str:
    what = st.family_params.get("offset_set", f"offset={st.offset}")
    return f"repair elastico {what} q={st.n_quadrants}"


def run_repair_elastic() -> None:
    # A1: serve un run di riferimento senza errori e con il file d'istanza per ogni istanza; si controlla prima di
    # iniziare, così un riferimento mancante si scopre subito e non dopo le ore di scale_random
    runner_A = MCPA_Runner(OUT_A, threads=THREADS)
    settings_A1 = campaign_repair_elastic_A1()

    def usable(instance_id):
        ref = runner_A.global_references.get(instance_id)
        return (ref is not None and not ref.get("error") and not ref.get("global_error")
                and os.path.isfile(os.path.join(runner_A.instances_dir, f"{instance_id}.json.gz")))
    missing = [st.instance_id for st in settings_A1 if not usable(st.instance_id)]
    if missing:
        raise SystemExit(f"{OUT_A}: manca un run di riferimento utilizzabile per {len(missing)} istanze "
                         f"(per esempio {missing[0]})")

    run_scale(OUT_SCALE_RANDOM, campaign_repair_elastic_random(), block_label_repair_elastic, run_global=False)
    runner_A = MCPA_Runner(OUT_A, threads=THREADS)   # riletto: la ripresa salta i run già fatti
    runner_A.run_all(settings_A1, run_global=False, label_fn=lambda st: f"repair elastico {block_label_A(st)} "
                                                                       f"q={st.n_quadrants} offset={st.offset}")


# ----- repair elastico + passo di miglioramento (workflow/specs/repair-improvement.md, Task 3a) -----
# run "solo euristica" con repair_mode = "elastic" e improve = True sulle istanze già risolte: prima le 18 di
# scale_random (impostazioni della prova di scala), poi le 120 della campagna A1 (cartella e impostazioni della campagna)

# metodo finale (workflow/specs/repair-improvement.md, Task 7): come sopra, con il repair model senza obiettivo (I11);
# stesse istanze, id diversi da quelli del lotto repair_improve
FINAL_METHOD = dict(repair_mode="elastic", improve=True, repair_objective=False)


def campaign_repair_improve_random(final: bool = False) -> list[MCPA_Instance_Settings]:
    method = FINAL_METHOD if final else dict(repair_mode="elastic", improve=True)
    return [replace(st, **method) for st in campaign_scale_random()]


def campaign_repair_improve_A1(final: bool = False) -> list[MCPA_Instance_Settings]:
    method = FINAL_METHOD if final else dict(repair_mode="elastic", improve=True)
    return [replace(st, **method) for st in campaign_A_base()]


def block_label_repair_improve(st: MCPA_Instance_Settings) -> str:
    what = st.family_params.get("offset_set", f"offset={st.offset}")
    return f"{_improve_label(st)} {what} q={st.n_quadrants}"


def _improve_label(st: MCPA_Instance_Settings) -> str:
    return "repair elastico + passo" if st.repair_objective else "metodo finale"


def run_repair_improve(final: bool = False) -> None:
    # come run_repair_elastic: i riferimenti della A1 si controllano prima di iniziare
    runner_A = MCPA_Runner(OUT_A, threads=THREADS)
    settings_A1 = campaign_repair_improve_A1(final)

    def usable(instance_id):
        ref = runner_A.global_references.get(instance_id)
        return (ref is not None and not ref.get("error") and not ref.get("global_error")
                and os.path.isfile(os.path.join(runner_A.instances_dir, f"{instance_id}.json.gz")))
    missing = [st.instance_id for st in settings_A1 if not usable(st.instance_id)]
    if missing:
        raise SystemExit(f"{OUT_A}: manca un run di riferimento utilizzabile per {len(missing)} istanze "
                         f"(per esempio {missing[0]})")

    run_scale(OUT_SCALE_RANDOM, campaign_repair_improve_random(final), block_label_repair_improve, run_global=False)
    runner_A = MCPA_Runner(OUT_A, threads=THREADS)   # riletto: la ripresa salta i run già fatti
    runner_A.run_all(settings_A1, run_global=False, label_fn=lambda st: f"{_improve_label(st)} {block_label_A(st)} "
                                                                       f"q={st.n_quadrants} offset={st.offset}")


# ----- metodo finale su tutte le campagne (decisione del leader del 06/12/2026) -----
# campagna A (A1-A4), campagna B e ablazioni con il metodo finale, solo euristica, riusando il modello completo già
# risolto nelle cartelle delle campagne. La A1 coincide con quella del lotto repair_final (stessi id): la ripresa salta
# i run già fatti. I riferimenti di tutti i lotti richiesti si controllano prima di iniziare. final_scale: prova di scala
# a offset fissi (scale, 27 istanze) con le impostazioni del suo lotto (run_scale); scale_random è già nel lotto
# repair_final
FINAL_CAMPAIGNS = ("final_A", "final_B", "final_ablations", "final_scale")


def campaign_final_A() -> list[MCPA_Instance_Settings]:
    return [replace(st, **FINAL_METHOD) for st in campaign_A()]                                              # 720


def campaign_final_B() -> list[MCPA_Instance_Settings]:
    return [replace(st, **FINAL_METHOD) for st in campaign_B()]                                              # 200


def campaign_final_ablations() -> list[MCPA_Instance_Settings]:
    # stesse liste di run_ablations_A; anche per k = 5 e 15 il modello completo è già risolto (k cambia l'istanza,
    # quindi il riferimento è quello del run dell'ablazione con lo stesso k)
    base = campaign_A_base()
    reduced = [st for st in base if st.n_quadrants in Q_REDUCED]
    settings = ([replace(st, partitioner="random") for st in base]                                           # 120
                + [replace(st, max_cluster_size=round(f * M_STAR)) for st in reduced for f in (0.5, 0.75, 1.25, 1.5)]  # 240
                + [replace(st, k=k) for st in reduced for k in (5, 15)])                                      # 120
    return [replace(st, **FINAL_METHOD) for st in settings]


def campaign_final_scale() -> list[MCPA_Instance_Settings]:
    return [replace(st, **FINAL_METHOD) for st in campaign_scale()]                                          # 27


def block_label_ablation(st: MCPA_Instance_Settings) -> str:
    if st.partitioner != "nj":
        return f"partizione {st.partitioner}"
    if st.max_cluster_size != M_STAR:
        return f"M={st.max_cluster_size}"
    return f"k={st.k}"


def final_batch(campaign: str):
    # (cartella, run, nome del blocco) di un lotto del metodo finale. Dal 14/12/2026 il metodo finale ha il passo a
    # finestre (workflow/specs/improvement-neighbourhoods.md, Task 12): le liste campaign_final_* (passo a zona) restano
    # la definizione delle istanze e qui si applica WINDOW_METHOD; gli id coincidono con quelli del lotto window, quindi
    # la ripresa salta i run già fatti
    if campaign == "final_A":
        settings, label = campaign_final_A(), lambda st: f"metodo finale {block_label_A(st)} q={st.n_quadrants} offset={st.offset}"
    elif campaign == "final_B":
        settings, label = campaign_final_B(), lambda st: f"metodo finale {block_label_B(st)}"
    elif campaign == "final_scale":
        settings, label = campaign_final_scale(), lambda st: f"metodo finale {block_label_scale(st)}"
    else:
        settings, label = campaign_final_ablations(), lambda st: (f"metodo finale ablazione {block_label_ablation(st)} "
                                                                  f"q={st.n_quadrants} offset={st.offset}")
    out_dir = OUT_SCALE if campaign == "final_scale" else (OUT_B if campaign == "final_B" else OUT_A)
    return out_dir, [replace(st, **WINDOW_METHOD) for st in settings], label


def check_final_references(campaigns: list[str]) -> None:
    # si ferma prima di iniziare se per qualche istanza manca un run di riferimento utilizzabile
    for campaign in campaigns:
        out_dir, settings_list, _ = final_batch(campaign)
        runner = MCPA_Runner(out_dir, threads=THREADS)

        def usable(instance_id):
            ref = runner.global_references.get(instance_id)
            return (ref is not None and not ref.get("error") and not ref.get("global_error")
                    and os.path.isfile(os.path.join(runner.instances_dir, f"{instance_id}.json.gz")))
        missing = [st.instance_id for st in settings_list if not usable(st.instance_id)]
        if missing:
            raise SystemExit(f"{campaign}, {out_dir}: manca un run di riferimento utilizzabile per {len(missing)} istanze "
                             f"(per esempio {missing[0]})")


def run_final(campaign: str) -> None:
    # t* nel runner come nel lotto window (run_neighbourhood): serve al passo a finestre (W3)
    out_dir, settings_list, label_fn = final_batch(campaign)
    if campaign == "final_scale":   # similarità veloce e NodefileStart come nel lotto di scala originale
        run_scale(out_dir, settings_list, label_fn, run_global=False, nb_max_size=M_STAR, nb_target_time=T_STAR)
    else:
        MCPA_Runner(out_dir, threads=THREADS, nb_max_size=M_STAR, nb_target_time=T_STAR).run_all(
            settings_list, run_global=False, label_fn=label_fn)


# ----- passo a vicinati e limite di tempo del repair (workflow/specs/improvement-neighbourhoods.md, Task 4) -----
# metodo finale con il passo a vicinati (improve_mode = "neighbourhood") e il budget di 1800 s sul ciclo del repair (N1),
# solo euristica, sulle istanze che hanno una riga del metodo finale (senza errori) nel momento del primo lancio: la lista
# si salva in NB_LIST e i lanci successivi (ripresa) la riusano. Ogni lotto con le impostazioni del suo lotto originale.
# t* (N5): tempo mediano dello stress test a M* = 140 coppie (paper/figures/results/stress_cpa.csv); tetto M* = M_STAR
T_STAR = 3.5
NB_METHOD = dict(FINAL_METHOD, improve_mode="neighbourhood", repair_budget=1800)
NB_LIST = "results/mcpa/neighbourhood_list.json"
# passo a finestre (revisione del 12/12/2026, Task 9): stesso budget del repair, t* come sopra (W3, nessun tetto M*);
# stesse istanze del lotto a vicinati (stessa lista NB_LIST: se c'è già si riusa, altrimenti si costruisce con la stessa
# regola al primo lancio)
WINDOW_METHOD = dict(FINAL_METHOD, improve_mode="window", repair_budget=1800)
STEP_METHODS = {"neighbourhood": (NB_METHOD, "vicinati"), "window": (WINDOW_METHOD, "finestre")}


def neighbourhood_batches(prefix: str = "vicinati"):
    # (nome, cartella, run del metodo finale, etichetta, lotto di scala)
    return [
        ("final_A", OUT_A, campaign_final_A(),
         lambda st: f"{prefix} {block_label_A(st)} q={st.n_quadrants} offset={st.offset}", False),
        ("final_B", OUT_B, campaign_final_B(), lambda st: f"{prefix} {block_label_B(st)}", False),
        ("scale_random", OUT_SCALE_RANDOM, campaign_repair_improve_random(final=True),
         lambda st: f"{prefix} {block_label_random(st)}", True),
        ("final_scale", OUT_SCALE, campaign_final_scale(), lambda st: f"{prefix} {block_label_scale(st)}", True),
        # ablazioni fuori ambito (spec, "Fuori ambito"; revisione del code-reviewer dell'11/12/2026)
    ]


def neighbourhood_lists(mode: str = "neighbourhood"):
    """
    Lotti del passo a vicinati (mode = "neighbourhood") o a finestre ("window"): per ogni lotto del metodo finale, i run
    con una riga senza errori nella cartella al primo lancio (lista salvata in NB_LIST, riusata ai lanci successivi e
    dall'altro passo), con il metodo del passo (STEP_METHODS).
    """
    method, prefix = STEP_METHODS[mode]
    saved = None
    if os.path.isfile(NB_LIST):
        with open(NB_LIST, encoding="utf-8") as f:
            saved = json.load(f)["lists"]
    out, new = [], {}
    for name, out_dir, settings_list, label_fn, scale in neighbourhood_batches(prefix):
        if saved is None:
            done = set()
            path = os.path.join(out_dir, "results.jsonl")
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as f:
                    done = {r["id"] for r in (json.loads(l) for l in f if l.strip()) if not r.get("error")}
            new[name] = [st.run_id for st in settings_list if st.run_id in done]
        keep = set(new[name] if saved is None else saved.get(name, []))
        out.append((name, out_dir, [replace(st, **method) for st in settings_list if st.run_id in keep], label_fn,
                    scale))
    return out, (new if saved is None else None)


def save_neighbourhood_list(path: str, lists: dict | None) -> None:
    # lista salvata solo al primo lancio e dopo il controllo dei riferimenti (se manca un riferimento non si scrive nulla)
    if lists is None:
        return
    from datetime import datetime
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"created": datetime.now().isoformat(timespec="seconds"), "lists": lists}, f, indent=1)


def run_neighbourhood(mode: str = "neighbourhood") -> None:
    batches, new_lists = neighbourhood_lists(mode)
    prefix = STEP_METHODS[mode][1]
    for name, out_dir, settings_list, _, _ in batches:     # riferimenti controllati prima di iniziare
        runner = MCPA_Runner(out_dir, threads=THREADS)

        def usable(instance_id):
            ref = runner.global_references.get(instance_id)
            return (ref is not None and not ref.get("error") and not ref.get("global_error")
                    and os.path.isfile(os.path.join(runner.instances_dir, f"{instance_id}.json.gz")))
        missing = [st.instance_id for st in settings_list if not usable(st.instance_id)]
        if missing:
            raise SystemExit(f"{prefix} {name}, {out_dir}: manca un run di riferimento utilizzabile per {len(missing)} "
                             f"istanze (per esempio {missing[0]})")
    save_neighbourhood_list(NB_LIST, new_lists)
    for name, out_dir, settings_list, label_fn, scale in batches:
        print(f"passo a {prefix}, lotto {name}: {len(settings_list)} run")
        if not settings_list:
            continue
        if scale:
            run_scale(out_dir, settings_list, label_fn, run_global=False, nb_max_size=M_STAR, nb_target_time=T_STAR)
        else:
            MCPA_Runner(out_dir, threads=THREADS, nb_max_size=M_STAR, nb_target_time=T_STAR).run_all(
                settings_list, run_global=False, label_fn=label_fn)


def campaign_tuning() -> list[MCPA_Instance_Settings]:
    # istanze di taratura (tipo A1): 4 offset x 2 q x 3 repliche = 24, con la prima variante di similarità
    return _independent_seeds([_quadrant_settings(q, o, r, **TUNING_VARIANTS[0])
                               for q in TUNING_Q for o in TUNING_OFFSETS for r in TUNING_REPLICAS])


def run_tuning(runner: MCPA_Runner):
    instances = campaign_tuning()
    runner.run_all(instances)                                                                   # 24 run con il globale
    for variant in TUNING_VARIANTS[1:]:
        runner.run_all([replace(st, **variant) for st in instances], run_global=False)         # 5 x 24 run solo euristica


def campaign_tuning_similarity() -> list[MCPA_Instance_Settings]:
    # istanze piccole: 3 offset x 2 q x 42 repliche = 252, con la prima variante di similarità
    settings = []
    for q in TUNING_Q:
        grid_side = (2 if q <= 4 else 3) * TUNING_SMALL_GRID_SIDE
        for o in TUNING_SMALL_OFFSETS:
            for r in TUNING_SMALL_REPLICAS:
                settings.append(_quadrant_settings(q, o, r, grid_side=grid_side, n_pairs_per_quadrant=TUNING_SMALL_N_PAIRS,
                                                   max_cluster_size=TUNING_SMALL_M, **TUNING_VARIANTS[0]))
    return _independent_seeds(settings)


def run_tuning_similarity(runner: MCPA_Runner):
    instances = campaign_tuning_similarity()
    runner.run_all(instances)                                                                   # 252 run con il globale
    for variant in TUNING_VARIANTS[1:]:
        runner.run_all([replace(st, **variant) for st in instances], run_global=False)         # 5 x 252 run solo euristica


def run_ablations_A(runner: MCPA_Runner):
    # da lanciare dopo la campagna A, nella stessa cartella (servono i run di riferimento con il globale)
    base = campaign_A_base()
    reduced = [st for st in base if st.n_quadrants in Q_REDUCED]

    runner.run_all([replace(st, partitioner="random") for st in base], run_global=False)                              # 120
    runner.run_all([replace(st, max_cluster_size=round(f * M_STAR)) for st in reduced for f in (0.5, 0.75, 1.25, 1.5)],
                   run_global=False)                                                                                   # 240
    # TODO (analisi e ISA): k qui è il valore NOMINALE. Se il modello completo è infeasible le opzioni vengono estese, quindi
    # nelle analisi va usato il numero effettivo di opzioni per coppia, n_paths_heuristic / n_pairs (vedi isa/IsaInterface/test_isa.py)
    runner.run_all([replace(st, k=k) for st in reduced for k in (5, 15)])                                              # 120, k cambia il modello: serve il globale


def block_label_A(st: MCPA_Instance_Settings) -> str:
    # nome del blocco della campagna A, solo per la stampa a video
    if st.resources_capacity != 5:
        return f"A2 c={st.resources_capacity}"
    if (st.demand_min, st.demand_max) != (5, 5):
        return f"A3 demand {st.demand_min}-{st.demand_max}"
    if st.n_pairs_per_quadrant != N_PAIRS_BASE:
        return f"A4 rho={st.n_pairs_per_quadrant / N_PAIRS_BASE:g}"
    return "A1"


def block_label_B(st: MCPA_Instance_Settings) -> str:
    # nome della sottofamiglia della campagna B, solo per la stampa a video
    size = "mass q=4" if st.grid_side == 2 * BASE_GRID_SIDE else "mass q=6"
    if st.family == "hotspots":
        return f"B2 hotspots, {size}"
    if st.remove_rnd_nodes_flag or st.family_params.get("obstacles"):
        return f"B3 obstacles, {size}"
    return f"B1 uniform, {size}"


def remove_runs_outside_A1():
    # cancella da OUT_A tutti i run delle istanze che non appartengono al blocco A1 (copia di sicurezza in OUT_A + "_backup");
    # da eseguire a campagna ferma
    import csv
    import os
    import shutil

    shutil.copytree(OUT_A, OUT_A + "_backup")   # si ferma con un errore se la copia esiste già, così non la sovrascrive
    keep = {st.instance_id for st in campaign_A_base()}

    results_file = os.path.join(OUT_A, "results.jsonl")
    with open(results_file, encoding="utf8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    removed_runs = {r["id"] for r in rows if r["instance_id"] not in keep}
    removed_instances = {r["instance_id"] for r in rows if r["instance_id"] not in keep}
    with open(results_file, "w", encoding="utf8") as fh:
        for r in rows:
            if r["id"] not in removed_runs:
                fh.write(json.dumps(r) + "\n")

    for name in ("clusters.csv", "incumbents.csv"):
        path = os.path.join(OUT_A, name)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf8", newline="") as fh:
            reader = csv.DictReader(fh)
            fields = reader.fieldnames
            kept = [row for row in reader if row["id"] not in removed_runs]
        with open(path, "w", encoding="utf8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept)

    for instance_id in removed_instances:
        path = os.path.join(OUT_A, "instances", f"{instance_id}.json.gz")
        if os.path.isfile(path):
            os.remove(path)

    print(f"rimossi {len(removed_runs)} run e {len(removed_instances)} istanze; copia di sicurezza in {OUT_A}_backup")

def remove_runs_B(first: int = 101, last: int = 117):
  # cancella da OUT_B i run delle istanze di campaign_B() dalla posizione first alla posizione last (incluse, contando da 1,
  # come nella stampa "i/n" del runner): righe di results.jsonl, clusters.csv, incumbents.csv e file d'istanza.
  # Copia di sicurezza in OUT_B + "_backup"; da eseguire a campagna ferma
  import csv
  import os
  import shutil

  instances = campaign_B()
  remove = {st.instance_id for st in instances[first - 1:last]}
  print(f"istanze da cancellare: {len(remove)}  (dalla {first}: {block_label_B(instances[first - 1])}, "
        f"alla {last}: {block_label_B(instances[last - 1])})")

  shutil.copytree(OUT_B, OUT_B + "_backup")   # si ferma con un errore se la copia esiste già, così non la sovrascrive

  results_file = os.path.join(OUT_B, "results.jsonl")
  with open(results_file, encoding="utf8") as fh:
      rows = [json.loads(line) for line in fh if line.strip()]
  removed_rows = [r for r in rows if r["instance_id"] in remove]
  removed_runs = {r["id"] for r in removed_rows}
  with open(results_file, "w", encoding="utf8") as fh:
      for r in rows:
          if r["id"] not in removed_runs:
              fh.write(json.dumps(r) + "\n")

  for name in ("clusters.csv", "incumbents.csv"):
      path = os.path.join(OUT_B, name)
      if not os.path.isfile(path):
          continue
      with open(path, encoding="utf8", newline="") as fh:
          reader = csv.DictReader(fh)
          fields = reader.fieldnames
          kept = [row for row in reader if row["id"] not in removed_runs]
      with open(path, "w", encoding="utf8", newline="") as fh:
          writer = csv.DictWriter(fh, fieldnames=fields)
          writer.writeheader()
          writer.writerows(kept)

  for instance_id in remove:
      path = os.path.join(OUT_B, "instances", f"{instance_id}.json.gz")
      if os.path.isfile(path):
          os.remove(path)

  n_err = sum(1 for r in removed_rows if r.get("global_error") or r.get("error"))
  print(f"rimossi {len(removed_runs)} run ({n_err} con errore) di {len(remove)} istanze; "
        f"righe rimaste in results.jsonl: {len(rows) - len(removed_rows)}; copia di sicurezza in {OUT_B}_backup")


def expected_runs_A() -> list[MCPA_Instance_Settings]:
    # tutti i run che il codice attuale prevede nella cartella della campagna A: campagna + ablazioni + A1 con il repair
    # per componenti + A1 con il repair elastico + A1 con il repair elastico e il passo di miglioramento + A1 con il
    # metodo finale + campagna A e ablazioni con il metodo finale + campagna A con il passo a vicinati e a finestre +
    # ablazioni con il passo a finestre (Task 12 di improvement-neighbourhoods.md; le tre liste delle ablazioni devono
    # restare uguali a quelle di run_ablations_A e di campaign_final_ablations)
    base = campaign_A_base()
    reduced = [st for st in base if st.n_quadrants in Q_REDUCED]
    return (campaign_A()
            + [replace(st, partitioner="random") for st in base]
            + [replace(st, max_cluster_size=round(f * M_STAR)) for st in reduced for f in (0.5, 0.75, 1.25, 1.5)]
            + [replace(st, k=k) for st in reduced for k in (5, 15)]
            + campaign_repair_components_A1()
            + campaign_repair_elastic_A1()
            + campaign_repair_improve_A1()
            + campaign_repair_improve_A1(final=True)
            + campaign_final_A()
            + campaign_final_ablations()
            + [replace(st, **NB_METHOD) for st in campaign_final_A()]
            + [replace(st, **WINDOW_METHOD) for st in campaign_final_A()]
            + [replace(st, **WINDOW_METHOD) for st in campaign_final_ablations()])   # Task 12


def remove_unexpected_runs_A(dry_run: bool = True, out_dir: str = OUT_A):
    """
    Toglie dalla cartella della campagna A i run che il codice attuale non prevede (vecchi valori del blocco A4, con
    112, 126, 154 o 168 coppie per blocco): righe di results.jsonl, clusters.csv, incumbents.csv, infeasible_attempts.csv
    e i file d'istanza che non servono più a nessun run rimasto. Con dry_run=True stampa solo cosa verrebbe tolto.
    Prima di modificare fa una copia di sicurezza in out_dir + "_backup_before_clean". Da eseguire a campagna ferma.

    Sicurezza: si toglie un run solo se il suo id non è tra quelli previsti; se tra i run da togliere ce n'è uno con un
    numero di coppie per blocco usato dalla campagna attuale, la funzione si ferma senza toccare nulla.
    """
    import csv
    import os
    import shutil
    from collections import Counter

    expected = expected_runs_A()
    expected_ids = {st.run_id for st in expected}
    valid_n_pairs = {st.n_pairs_per_quadrant for st in expected}

    results_file = os.path.join(out_dir, "results.jsonl")
    with open(results_file, encoding="utf8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    to_remove = [r for r in rows if r["id"] not in expected_ids]
    kept = [r for r in rows if r["id"] in expected_ids]
    removed_ids = {r["id"] for r in to_remove}
    kept_instances = {r["instance_id"] for r in kept}
    orphan_instances = {r["instance_id"] for r in to_remove} - kept_instances

    print(f"{out_dir}: {len(rows)} run, previsti {len(expected_ids)} (presenti {len(kept)}, mancanti {len(expected_ids) - len(kept)}), "
          f"da togliere {len(to_remove)}, file d'istanza da togliere {len(orphan_instances)}")
    summary = Counter((r["n_quadrants"], r["n_pairs_per_quadrant"], r["resources_capacity"], r["k"], r["max_cluster_size"],
                       r["partitioner"]) for r in to_remove)
    for (q, n_pairs, c, k, m, part), count in sorted(summary.items()):
        print(f"  da togliere: {count:3d} run  q={q} coppie per blocco={n_pairs} c={c} k={k} M={m} part={part}")
    if to_remove:
        print(f"  avviati tra {min(r['started_at'] for r in to_remove)} e {max(r['started_at'] for r in to_remove)}")

    suspicious = [r for r in to_remove if r["n_pairs_per_quadrant"] in valid_n_pairs]
    if suspicious:
        raise SystemExit(f"FERMO: {len(suspicious)} run da togliere hanno un numero di coppie per blocco usato dalla campagna attuale "
                         f"({sorted(valid_n_pairs)}): controllare a mano prima di cancellare. Nessun file è stato modificato.")
    if dry_run or not to_remove:
        print("nessun file modificato" + (" (prova: usare clean_A per cancellare davvero)" if to_remove else ""))
        return

    shutil.copytree(out_dir, out_dir + "_backup_before_clean")   # si ferma con un errore se la copia esiste già

    with open(results_file, "w", encoding="utf8") as fh:
        for r in kept:
            fh.write(json.dumps(r) + "\n")

    for name in ("clusters.csv", "incumbents.csv", "infeasible_attempts.csv"):
        path = os.path.join(out_dir, name)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf8", newline="") as fh:
            reader = csv.DictReader(fh)
            fields = reader.fieldnames
            all_rows = list(reader)
        kept_rows = [row for row in all_rows if row["id"] not in removed_ids]
        with open(path, "w", encoding="utf8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept_rows)
        print(f"  {name}: tolte {len(all_rows) - len(kept_rows)} righe, rimaste {len(kept_rows)}")

    n_files = 0
    for instance_id in orphan_instances:
        path = os.path.join(out_dir, "instances", f"{instance_id}.json.gz")
        if os.path.isfile(path):
            os.remove(path)
            n_files += 1
    print(f"tolti {len(to_remove)} run e {n_files} file d'istanza; rimasti {len(kept)} run in results.jsonl; "
          f"copia di sicurezza in {out_dir}_backup_before_clean")



if __name__ == '__main__':
    # i percorsi dei risultati (results/...) sono relativi a code/: si lavora sempre da qui, da qualunque cartella si lanci
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Campagne MCPA")
    # senza argomenti (es. pulsante Run di PyCharm) lancia A e B; rilanciando riprende dai run non ancora completati
    parser.add_argument("campaign", nargs="*", default=["A", "B"],
                        help="campagne da lanciare: tuning, tuning_similarity, A, B, ablations_A, infeasible_attempts, "
                             "scale, scale_random, scale_groups, scale_cap56, repair_components, repair_components_A1, "
                             "repair_elastic, repair_improve, repair_final, final_A, final_B, final_ablations, final_scale, "
                             "neighbourhood, window "
                             "(default: A B; A, B e ablations_A usano il repair di ottobre, final_* il metodo finale, "
                             "dal 14/12/2026 con il passo a finestre)")
    args = parser.parse_args()
    valid = ("tuning", "tuning_similarity", "A", "B", "ablations_A", "infeasible_attempts", "check_A", "clean_A", "scale",
             "scale_random", "scale_groups", "scale_cap56", "repair_components", "repair_components_A1", "repair_elastic",
             "repair_improve", "repair_final", "neighbourhood", "window") + FINAL_CAMPAIGNS
    invalid = [c for c in args.campaign if c not in valid]
    if invalid:
        parser.error(f"campagne non valide: {invalid} (scegliere tra {', '.join(valid)})")

    # run della cartella della campagna A che il codice attuale non prevede: check_A li elenca soltanto, clean_A li toglie
    # (con copia di sicurezza). Poi ci si ferma
    if "check_A" in args.campaign or "clean_A" in args.campaign:
        remove_unexpected_runs_A(dry_run="clean_A" not in args.campaign)
        raise SystemExit(0)

    # tempo dei tentativi infeasible del modello completo, per le istanze di A e B (ablazioni comprese) in cui le opzioni sono
    # state estese: non modifica i risultati, scrive infeasible_attempts.csv nelle cartelle delle campagne e si ferma
    if "infeasible_attempts" in args.campaign:
        from caps.mcpa.scalability.mcpa_infeasible_attempts import measure_infeasible_attempts
        for out_dir in (OUT_A, OUT_B):
            measure_infeasible_attempts(out_dir, threads=THREADS)
        raise SystemExit(0)

    # taratura della similarità su istanze piccole: si esegue, si analizza e ci si ferma
    if "tuning_similarity" in args.campaign:
        from caps.mcpa.scalability.mcpa_tuning_analysis import analyze_tuning
        run_tuning_similarity(MCPA_Runner(OUT_TUNING_SIMILARITY, threads=THREADS))
        analyze_tuning(OUT_TUNING_SIMILARITY)
        raise SystemExit(0)

    # prima di tutto lo stress test per M*: alla fine ci si ferma per scegliere M* dai grafici
    if not STRESS_DONE:
        run_mcpa_stress_test(OUT_STRESS, resources_capacity=5, grid_side=BASE_GRID_SIDE, k=K, threads=THREADS)
        print("\nStress test concluso: scegliere M* dai grafici, aggiornare N_PAIRS_BASE e M_STAR, impostare STRESS_DONE = True "
              "in main.py e rilanciare.")
        raise SystemExit(0)

    # finché la taratura non è conclusa si esegue solo quella, poi ci si ferma per analizzarla
    if not TUNING_DONE or "tuning" in args.campaign:
        from caps.mcpa.scalability.mcpa_tuning_analysis import analyze_tuning
        run_tuning(MCPA_Runner(OUT_TUNING, threads=THREADS))
        analyze_tuning(OUT_TUNING)
        print("\nTaratura conclusa: scegliere la variante, impostare SIMILARITY e TUNING_DONE = True in main.py "
              "e rilanciare per eseguire le campagne.")
        raise SystemExit(0)

    # lotti del metodo finale: riferimenti di tutti quelli richiesti controllati prima di iniziare
    check_final_references([c for c in args.campaign if c in FINAL_CAMPAIGNS])

    for campaign in args.campaign:
        if campaign in FINAL_CAMPAIGNS:
            run_final(campaign)
        elif campaign == "neighbourhood":    # workflow/specs/improvement-neighbourhoods.md, Task 4
            run_neighbourhood()
        elif campaign == "window":           # stessa spec, revisione del 12/12/2026, Task 9
            run_neighbourhood("window")
        elif campaign == "A":
            MCPA_Runner(OUT_A, threads=THREADS).run_all(campaign_A(), label_fn=block_label_A)
        elif campaign == "B":
            MCPA_Runner(OUT_B, threads=THREADS).run_all(campaign_B(), label_fn=block_label_B)
        elif campaign == "ablations_A":
            run_ablations_A(MCPA_Runner(OUT_A, threads=THREADS))
        elif campaign == "scale":
            run_scale(OUT_SCALE, campaign_scale(), block_label_scale)
        elif campaign == "repair_components":
            run_scale(OUT_SCALE_RANDOM, campaign_repair_components_random(), block_label_repair, run_global=False)
            run_scale(OUT_SCALE, campaign_repair_components_control(), block_label_repair, run_global=False)
        elif campaign == "repair_components_A1":
            run_repair_components_A1()
        elif campaign == "repair_elastic":   # workflow/specs/repair-elastic.md, Task 3
            run_repair_elastic()
        elif campaign == "repair_improve":   # workflow/specs/repair-improvement.md, Task 3a
            run_repair_improve()
        elif campaign == "repair_final":     # stessa spec, Task 7: metodo finale
            run_repair_improve(final=True)
        elif campaign == "scale_random":
            run_scale(OUT_SCALE_RANDOM, campaign_scale_random(), block_label_random)
        elif campaign == "scale_groups":
            run_scale(OUT_SCALE_GROUPS, campaign_scale_groups(), block_label_groups)
        elif campaign == "scale_cap56":
            run_scale(OUT_SCALE_CAP56, campaign_scale_cap56(), block_label_cap56)












# todo single source sono apposto
# todo TB sono apposto quando uso Multi Source, quando uso Single Source sembrerebbe apposto quando modifico SSCFL_Heuristic_solver -> _compute_shipping_cost -> vedere commento
# todo multi source (TEST_BED_C) sono da trovare le soluzioni. Esistono anche TEST_BED_A e TEST_BED_C a questo link: http://wpage.unina.it/sforza/test/
