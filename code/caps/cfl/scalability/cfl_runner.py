import gzip
import hashlib
import json
import os
import subprocess
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, asdict, field
from datetime import datetime
from typing import Callable

import pandas as pd

from caps.cfl.elements.cfl_environment import CFL_Environment
from caps.cfl.solver.cfl_heuristic_solver import total_solution_cost
from caps.cfl.solver.single_source.sscfl_heuristic_solver import SSCFL_Heuristic_Solver
from caps.cfl.solver.single_source.sscfl_critical_resources import SSCFL_Critical_Resources
from caps.cfl.solver.multi_source.mscfl_heuristic_solver import MSCFL_Heuristic_solver
from caps.cfl.solver.multi_source.mscfl_critical_resources import MSCFL_Critical_Resources
from caps.general.component_repair import Component_Repair
from caps.general.general_solver import ELASTIC_COLUMNS, FIXED_WINDOW_MODES
from caps.general.improvement import IMPROVE_COLUMNS
from caps.general.neighbourhood import NEIGHBOURHOOD_COLUMNS
from caps.general.regime import Regime_Mixin
from caps.general.window import WINDOW_COLUMNS
from utils import implementation

# ultimo repair model (I6 di workflow/specs/repair-improvement.md): prima soluzione e durata della risoluzione; None
# senza repair e con il repair per componenti
REPAIR_LAST_COLUMNS = ("repair_last_first_solution_time", "repair_last_resolution_time")


# indicatori scalari calcolati dall'environment durante il clustering (quelli per cluster vanno in clusters.csv)
INDICATORS = [
    "similarity_index", "max_mean_intercluster_similarity", "silhouette_score",
    "global_congestion_index_absolute", "global_congestion_ratio_max",
    "cross_congestion_index_absolute", "cross_congestion_rate", "cross_congestion_share",
    "normalized_macro_components", "max_eigengap", "clustering_distortion_ratio",
    "interaction_density", "similarity_gini", "similarity_skewness", "mass_cv", "boundary_entities_ratio",
    "partition_entropy", "critical_resources_ratio", "congestion_gini", "cross_cluster_footprint_density",
    "average_footprint_breadth", "average_guaranteed_slack", "space_to_mass_ratio",
]

# impostazioni del metodo: non cambiano l'istanza né il modello globale, quindi più run possono condividere lo stesso globale
METHOD_FIELDS = ("max_cluster_size", "partitioner", "sim_weighting", "sim_beta", "resource_weights", "repair_mode",
                 "sim_activation_lambda", "sim_activation_h", "improve", "repair_objective", "improve_mode",
                 "repair_budget", "sim_capacity_cap")
# campi di metodo aggiunti dopo le prime campagne: con il valore di default non entrano nell'id del run, così gli id
# dei run già fatti non cambiano (repair_mode: workflow/specs/repair-components.md, Task 2; sim_activation_*:
# workflow/specs/similarity-activation.md, Task 1; improve: workflow/specs/repair-improvement.md, Task 3;
# repair_objective: stessa spec, Task 7; improve_mode e repair_budget: workflow/specs/improvement-neighbourhoods.md, N8;
# sim_capacity_cap: workflow/specs/option-capacity-weights.md, P3)
DEFAULT_ONLY_FIELDS = {"repair_mode": "global", "sim_activation_lambda": 0.0, "sim_activation_h": "linear", "improve": False,
                       "repair_objective": True, "improve_mode": "zone", "repair_budget": None, "sim_capacity_cap": False}
# campi d'istanza aggiunti per le istanze di letteratura (workflow/specs/literature-instances.md, Task 3): vuoti nelle
# istanze generate, dove non entrano né nell'id dell'istanza né in quello del run (gli id già fatti non cambiano)
LITERATURE_FIELDS = ("instance_file", "instance_format", "instance_set")
LITERATURE_FAMILY = "literature"
# cartella code/: i file delle istanze di letteratura si indicano relativi a questa, con "/" (stessi id su ogni macchina)
CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

GLOBAL_COLUMNS = ("global_status", "global_n_resolutions", "global_model_time", "global_resolution_time", "global_time",
                  "global_infeasible_time", "global_model_times", "global_resolution_times", "global_time_limit", "global_UB", "global_LB", "global_mip_gap", "global_n_incumbents", "global_error",
                  "global_n_open_facilities", "global_opening_cost_share")

# variante -> (solver, risorse critiche)
VARIANTS = {"ss": (SSCFL_Heuristic_Solver, SSCFL_Critical_Resources), "sd": (MSCFL_Heuristic_solver, MSCFL_Critical_Resources)}

# tolleranza del controllo sulla soluzione finale: nel MS-CFL le quantità sono i valori continui di Gurobi, con residui
# numerici che sui singoli clienti e facility possono superare 1e-6; stessa tolleranza del passo a finestre (check_tol)
EPS = 1e-4


@dataclass
class CFL_Instance_Settings:
    variant: str                    # "ss" (single source) o "sd" (domanda divisibile): fa parte dell'istanza, cambia il modello globale
    grid_side: int
    n_quadrants: int
    n_clients_per_quadrant: int
    n_facilities_per_quadrant: int
    offset: int
    seed: int
    max_cluster_size: int
    k: int = 10
    generator: str = "cornuejols"
    capacity_ratio: float = 3.0
    opening_cost_scale: float = 1.0
    demand_range: tuple = (5, 35)
    capacity_range: tuple = (10, 160)
    resources_capacity: int | None = None     # solo per generator = "legacy"
    remove_rnd_nodes_flag: bool = False
    remove_percentage: float = 0.0
    partitioner: str = "nj"
    sim_weighting: str = "exponential"
    sim_beta: float | None = 1.0
    resource_weights: str = "linear"
    family: str = "quadrants"
    family_params: dict = field(default_factory=dict)   # parametri della famiglia (n_hotspots, sigma, noise, obstacles, ...)
    # "global" (repair attuale), "components" (caps/general/component_repair.py) o "elastic" (workflow/specs/repair-elastic.md)
    repair_mode: str = "global"
    sim_activation_lambda: float = 0.0   # peso λ del termine cooperativo (costi di attivazione) nella similarità; 0 = similarità attuale
    sim_activation_h: str = "linear"     # forma di h(r) nel termine cooperativo (solo "linear")
    # passo di miglioramento dopo il repair (workflow/specs/repair-improvement.md); solo con repair_mode "global" o
    # "elastic"; con la soluzione unita già ammissibile si esegue se ci sono facility condivise da più cluster (I4)
    improve: bool = False
    # metodo finale, solo con il passo (I11 della stessa spec): repair model senza obiettivo
    repair_objective: bool = True
    # tipo di passo: "zone" (repair-improvement.md) o "neighbourhood" (workflow/specs/improvement-neighbourhoods.md); il
    # passo a vicinati usa M* e t* passati al runner (N5)
    improve_mode: str = "zone"
    # budget del ciclo del repair in secondi (N1 della stessa spec); None = nessun limite complessivo
    repair_budget: float | None = None
    # tetto di capacità sui pesi delle opzioni nella similarità (workflow/specs/option-capacity-weights.md)
    sim_capacity_cap: bool = False
    # istanze di letteratura (family = "literature", workflow/specs/literature-instances.md): file relativo a code/ con
    # "/", formato del lettore ("orlib" o "tbed") e nome dell'insieme (es. "orlib", "holmberg", "yang", "tbed1",
    # "testbedC"); i campi della griglia e del generatore non si usano. Si costruiscono con literature_settings
    instance_file: str | None = None
    instance_format: str | None = None
    instance_set: str | None = None

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"variant '{self.variant}' non supportata (usare 'ss' o 'sd')")
        # le tuple diventano liste quando passano da JSON: le normalizzo per avere id stabili
        if self.demand_range is not None:
            self.demand_range = tuple(self.demand_range)
        if self.capacity_range is not None:
            self.capacity_range = tuple(self.capacity_range)
        # λ sempre float: 10 e 10.0 devono dare lo stesso id del run
        self.sim_activation_lambda = float(self.sim_activation_lambda)
        literature = [getattr(self, key) for key in LITERATURE_FIELDS]
        if self.is_literature:
            if any(value is None for value in literature):
                raise ValueError(f"le istanze di letteratura richiedono {LITERATURE_FIELDS}")
            self.instance_file = self.instance_file.replace("\\", "/")
        elif any(value is not None for value in literature):
            raise ValueError(f"{LITERATURE_FIELDS} valgono solo con family = '{LITERATURE_FAMILY}'")

    @property
    def is_literature(self) -> bool:
        return self.family == LITERATURE_FAMILY

    def instance_dict(self) -> dict:
        # i campi della letteratura entrano solo quando ci sono, così gli id delle istanze generate restano quelli di prima
        return {key: value for key, value in asdict(self).items()
                if key not in METHOD_FIELDS and not (key in LITERATURE_FIELDS and value is None)}

    @property
    def instance_id(self) -> str:
        # stessa istanza (generazione + variante) -> stesso id, qualunque sia il metodo
        if self.is_literature:
            # insieme, nome del file e variante (Task 3 della spec); k solo se diverso da quello delle campagne
            name = os.path.basename(self.instance_file)
            for ext in (".txt", ".dat", ".plc"):
                name = name[:-len(ext)] if name.endswith(ext) else name
            return f"{self.variant}_{LITERATURE_FAMILY}_{self.instance_set}_{name}" + (f"_k{self.k}" if self.k != 10 else "")
        key = json.dumps(self.instance_dict(), sort_keys=True)
        return f"{self.variant}_{self.family}_{hashlib.sha1(key.encode()).hexdigest()[:12]}"

    @property
    def run_id(self) -> str:
        # istanza + metodo: un id per ogni esecuzione dell'euristica (serve anche per riprendere una campagna interrotta)
        key = json.dumps({k: v for k, v in asdict(self).items()
                          if not (k in DEFAULT_ONLY_FIELDS and v == DEFAULT_ONLY_FIELDS[k])
                          and not (k in LITERATURE_FIELDS and v is None)}, sort_keys=True)
        return f"{self.instance_id}_{hashlib.sha1(key.encode()).hexdigest()[:8]}"

    @property
    def instance_path(self) -> str | None:
        return os.path.join(CODE_DIR, *self.instance_file.split("/")) if self.is_literature else None

    def make_environment(self) -> CFL_Environment:
        if self.is_literature:
            return CFL_Environment(
                max_cluster_size=self.max_cluster_size,
                k=self.k,
                sim_method=(self.sim_weighting, self.sim_beta),
                resource_weights=self.resource_weights,
                instance_file=self.instance_path,
                instance_format=self.instance_format,
                partitioner=self.partitioner,
                family=self.family,
                sim_activation_lambda=self.sim_activation_lambda,
                sim_activation_h=self.sim_activation_h,
                indivisible_demand=self.variant == "ss",
                sim_capacity_cap=self.sim_capacity_cap,
            )
        return CFL_Environment(
            grid_side=self.grid_side,
            max_cluster_size=self.max_cluster_size,
            n_quadrants=self.n_quadrants,
            n_clients_per_quadrant=self.n_clients_per_quadrant,
            n_facilities_per_quadrant=self.n_facilities_per_quadrant,
            resources_capacities=self.resources_capacity,
            offset=self.offset,
            k=self.k,
            reproducibility_flag=True,
            remove_rnd_nodes_flag=self.remove_rnd_nodes_flag,
            remove_percentage=self.remove_percentage,
            seed=self.seed,
            sim_method=(self.sim_weighting, self.sim_beta),
            resource_weights=self.resource_weights,
            partitioner=self.partitioner,
            family=self.family,
            family_params=self.family_params,
            generator=self.generator,
            capacity_ratio=self.capacity_ratio,
            opening_cost_scale=self.opening_cost_scale,
            demand_range=self.demand_range,
            capacity_range=self.capacity_range,
            sim_activation_lambda=self.sim_activation_lambda,
            sim_activation_h=self.sim_activation_h,
            indivisible_demand=self.variant == "ss",
            sim_capacity_cap=self.sim_capacity_cap,
        )


def literature_settings(variant: str, instance_set: str, instance_file: str, instance_format: str,
                        max_cluster_size: int, **kw) -> CFL_Instance_Settings:
    """
    Impostazioni di un'istanza di letteratura: instance_file relativo a code/; kw = campi del metodo (e k). I campi
    della griglia e del generatore restano vuoti (None): offset 0 e q = 1 sono valori veri delle istanze generate e non
    devono comparire nelle righe di letteratura (code-reviewer, 10/12/2026).
    """
    return CFL_Instance_Settings(
        variant=variant, grid_side=None, n_quadrants=None, n_clients_per_quadrant=None, n_facilities_per_quadrant=None,
        offset=None, seed=None, max_cluster_size=max_cluster_size, generator="file", capacity_ratio=None, opening_cost_scale=None,
        demand_range=None, capacity_range=None, family=LITERATURE_FAMILY, instance_file=instance_file,
        instance_format=instance_format, instance_set=instance_set, **kw)


def _file_values_sha1(path: str) -> str:
    # impronta dei valori del file, non dei byte: git cambia i fine riga tra Windows (CRLF) e Linux (LF) e molti file
    # Holmberg finiscono con byte nulli, quindi lo stesso file ha byte diversi sulle due macchine (code-reviewer, 10/12/2026)
    with open(path, encoding="ascii", errors="replace") as f:
        tokens = f.read().replace("\x00", " ").split()
    return hashlib.sha1(" ".join(tokens).encode()).hexdigest()


def _attr(model, name):
    # attributo Gurobi o None se non disponibile (es. nessuna soluzione trovata)
    try:
        return model.getAttr(name)
    except Exception:
        return None


def _json_default(o):
    # tipi numpy -> tipi Python
    return o.item() if hasattr(o, "item") else str(o)


def _read_jsonl(file_path: str) -> list[dict]:
    if not os.path.isfile(file_path):
        return []
    with open(file_path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_results(out_dir: str) -> pd.DataFrame:
    return pd.DataFrame(_read_jsonl(os.path.join(out_dir, "results.jsonl")))


def _git_version() -> str | None:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        # i risultati non contano: results.jsonl e machine.json committati e poi riscritti da un lotto ripreso non
        # rendono "sporco" il codice (revisione del code-reviewer del 18/12/2026)
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no", "--", ":(top)",
                                         ":(top,exclude)code/results"], text=True, stderr=subprocess.DEVNULL).strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return None


def _instance_fingerprint(env: CFL_Environment) -> str:
    clients = sorted((c.id, list(c.position), c.demand) for c in env.elements)
    facilities = sorted((f.id, list(f.position), f.capacity, f.activation_cost) for f in env.facilities)
    nodes = sorted(list(v) for v in env.G.nodes)
    return hashlib.sha1(json.dumps([clients, facilities, nodes]).encode()).hexdigest()


def _changed_k(env: CFL_Environment, reference_k: dict[int, int]) -> dict[int, int]:
    # solo i clienti la cui lista di facility candidate è stata allungata: dalle facility ordinate per distanza + k si ricostruisce tutto
    return {c.id: len(c.k_facilities) for c in env.elements if len(c.k_facilities) != reference_k[c.id]}


def _apply_k(env: CFL_Environment, k_by_client: dict, refresh_option_weights: bool = False) -> None:
    client_by_id = {c.id: c for c in env.elements}
    for cid, k in k_by_client.items():
        c = client_by_id[int(cid)]
        while len(c.k_facilities) < k:
            c.add_facility()
    if refresh_option_weights:
        _refresh_option_weights(env, k_by_client.keys())


def _refresh_option_weights(env: CFL_Environment, client_ids) -> None:
    # dopo un'estensione delle facility candidate i pesi delle opzioni vanno ricalcolati prima del clustering:
    # da loro dipendono similarità, pesi delle risorse e indicatori di congestione
    ids = {int(i) for i in client_ids}
    weighting, beta = env.sim_method
    cap_mode = env.option_cap_mode()
    for c in env.elements:
        if c.id in ids:
            c.build_option_weights(weighting, beta, env.cost_unit, cap_mode)


def _check_feasibility(env: CFL_Environment, variant: str) -> dict:
    # controllo sulla soluzione effettivamente assegnata a clienti e facility
    fac_by_id = {f.id: f for f in env.facilities}
    over = sum(1 for f in env.facilities if sum(f.shipment_by_client.values()) > f.capacity + EPS)
    unserved = sum(1 for c in env.elements if abs(sum(c.shipment_by_facility.values()) - c.demand) > EPS)
    from_closed = sum(1 for c in env.elements for fid, q in c.shipment_by_facility.items() if q > EPS and not fac_by_id[fid].is_open)
    negative = sum(1 for c in env.elements for q in c.shipment_by_facility.values() if q < -EPS)
    mismatch = sum(1 for c in env.elements for fid, q in c.shipment_by_facility.items()
                   if abs(fac_by_id[fid].shipment_by_client.get(c.id, 0) - q) > EPS)
    multi = sum(1 for c in env.elements if sum(1 for q in c.shipment_by_facility.values() if q > EPS) > 1) if variant == "ss" else 0
    # scarto massimo dai vincoli di domanda e capacità, per distinguere un residuo numerico da un errore vero
    violation = max(max((sum(f.shipment_by_client.values()) - f.capacity for f in env.facilities), default=0.0),
                    max((abs(sum(c.shipment_by_facility.values()) - c.demand) for c in env.elements), default=0.0), 0.0)
    feasible = over == 0 and unserved == 0 and from_closed == 0 and negative == 0 and mismatch == 0 and multi == 0
    return {"heuristic_overloaded_facilities": over, "heuristic_unserved_clients": unserved, "heuristic_shipments_from_closed": from_closed,
            "heuristic_negative_shipments": negative, "heuristic_inconsistent_shipments": mismatch, "heuristic_multi_source_clients": multi,
            "heuristic_max_violation": float(violation), "heuristic_solution_ok": feasible}


def load_instance(instance_path: str, settings: CFL_Instance_Settings | None = None, stage: str = "global") -> tuple[CFL_Environment, dict]:
    """
    Rigenera l'istanza e verifica che sia identica a quella salvata.
    settings: impostazioni con cui costruire l'environment (stessa istanza, metodo anche diverso); se None si usano quelle salvate.
    stage = "initial": facility candidate come generate; "global": dopo le estensioni del solver globale (quelle viste dall'euristica).
    """
    with gzip.open(instance_path, "rt") as f:
        data = json.load(f)

    saved = CFL_Instance_Settings(**data["settings"])
    if settings is None:
        settings = saved
    elif settings.instance_dict() != saved.instance_dict():
        raise ValueError(f"Le impostazioni non corrispondono all'istanza salvata ({instance_path})")

    env = settings.make_environment()
    if settings.is_literature and _file_values_sha1(settings.instance_path) != data["values_sha1"]:
        raise ValueError(f"Il file {settings.instance_file} non è quello usato per l'istanza salvata ({instance_path})")
    if _instance_fingerprint(env) != data["fingerprint"]:
        raise ValueError(f"L'istanza rigenerata non coincide con quella salvata ({instance_path}): il generatore è cambiato?")

    if stage == "global":
        _apply_k(env, data["k_after_global"], refresh_option_weights=True)
    elif stage != "initial":
        raise ValueError(f"stage '{stage}' non supportato")

    return env, data


def load_run(out_dir: str, run_id: str) -> CFL_Environment:
    """Istanza con le facility candidate viste dalla repair di un run: estensioni del globale + estensioni fatte dai cluster di quel run."""
    row = next(r for r in _read_jsonl(os.path.join(out_dir, "results.jsonl")) if r["id"] == run_id)
    settings = CFL_Instance_Settings(**{key: row[key] for key in CFL_Instance_Settings.__dataclass_fields__ if key in row})   # righe vecchie: senza repair_mode
    env, _ = load_instance(os.path.join(out_dir, "instances", f"{row['instance_id']}.json.gz"), settings, stage="global")
    _apply_k(env, row["k_extended_by_clusters"] or {})
    return env


class CFL_Runner(Regime_Mixin):
    def __init__(self, out_dir: str, threads: int | None = None, verbose: bool = True,
                 nb_max_size: float | None = None, nb_target_time: float | None = None):
        # nb_max_size (M*) e nb_target_time (t*) della variante: servono ai run con improve_mode = "neighbourhood"
        # (t* anche "window", M* anche FIXED_WINDOW_MODES)
        # (workflow/specs/improvement-neighbourhoods.md, N5)
        self.nb_max_size = nb_max_size
        self.nb_target_time = nb_target_time
        self.out_dir = out_dir
        self.instances_dir = os.path.join(out_dir, "instances")
        self.results_file = os.path.join(out_dir, "results.jsonl")   # una riga JSON per run: le colonne possono variare tra famiglie
        self.clusters_file = os.path.join(out_dir, "clusters.csv")
        self.incumbents_file = os.path.join(out_dir, "incumbents.csv")
        os.makedirs(self.instances_dir, exist_ok=True)

        self.verbose = verbose
        self.threads = threads
        if threads is not None:
            import gurobipy as gp
            gp.setParam("Threads", threads)   # vale per tutti i modelli creati dopo: globale, cluster e repair

        self.code_version = _git_version()

        rows = _read_jsonl(self.results_file)
        self.done_ids = {r["id"] for r in rows}
        # per ogni istanza, il primo run in cui è stato eseguito il globale (riferimento per i run "solo euristica")
        self.global_references: dict[str, dict] = {}
        for r in rows:
            if r.get("global_reference") == r["id"]:
                self.global_references.setdefault(r["instance_id"], r)
        self._incumbents = None   # caricati solo quando servono


    def run_all(self, settings_list: list[CFL_Instance_Settings], run_global: bool = True,
                label_fn: Callable[[CFL_Instance_Settings], str] | None = None):
        # label_fn (facoltativo) dà il nome del blocco di ogni istanza, stampato a video insieme all'avanzamento
        n = len(settings_list)
        for i, settings in enumerate(settings_list, start=1):
            label = label_fn(settings) if label_fn else ""
            self.run(settings, run_global, label=f"{label}  {i}/{n}".strip())


    def run(self, settings: CFL_Instance_Settings, run_global: bool = True, label: str = "") -> str:
        """
        run_global=True: risolve anche il modello globale (e salva l'istanza se è la prima volta); se l'istanza ha già un run di
        riferimento con il globale, questo viene riusato come con run_global=False.
        run_global=False: solo euristica; globale, incumbent e facility candidate estese vengono presi dal run di riferimento.
        label: solo per la stampa a video (es. blocco della campagna e avanzamento).
        """
        run_id, instance_id = settings.run_id, settings.instance_id
        prefix = f"[{label}]  " if label else ""
        if run_id in self.done_ids:
            if self.verbose:
                print(f"{prefix}{run_id} già presente, salto")
            return run_id

        # il globale non dipende dal metodo: se l'istanza ha già un run di riferimento lo si riusa invece di risolverlo di nuovo
        if run_global and instance_id in self.global_references:
            run_global = False

        Solver, Critical = VARIANTS[settings.variant]
        row = {"id": run_id, "instance_id": instance_id, **self._settings_columns(settings), "code_version": self.code_version,
               "threads": self.threads, **implementation.describe(), "started_at": datetime.now().isoformat(timespec="seconds"),
               "global_reference": run_id if run_global else None, "global_error": None, "error": None,
               "k_extended_by_clusters": None}
        cluster_rows, incumbent_rows = [], []
        env, data_to_save = None, None

        try:
            start = time.perf_counter()
            if run_global:
                env = settings.make_environment()
                initial_k = {c.id: len(c.k_facilities) for c in env.elements}
                row["instance_time"] = time.perf_counter() - start
                row.update(self._instance_columns(env))

                # un errore del globale (es. nessuna soluzione entro il limite) non ferma l'euristica
                global_solver = Solver(env.G, env.elements, env.facilities)
                try:
                    global_solver.solve()
                except Exception:
                    row["global_error"] = traceback.format_exc(limit=3).strip().splitlines()[-1]
                row.update(self._global_columns(env, global_solver))
                incumbent_rows = self._incumbent_rows(run_id, global_solver)
                # il modello completo non serve più: si libera prima dell'euristica (alle taglie grandi sono molti GB)
                if global_solver.m is not None:
                    global_solver.m.dispose()
                del global_solver
                k_after_global = _changed_k(env, initial_k)
                _refresh_option_weights(env, k_after_global)
                data_to_save = self._instance_data(settings, env, k_after_global)
            else:
                reference = self.global_references.get(instance_id)
                if reference is None:
                    raise RuntimeError(f"nessun run con il globale per l'istanza {instance_id}: eseguirlo prima con run_global=True")
                env, _ = load_instance(os.path.join(self.instances_dir, f"{instance_id}.json.gz"), settings, stage="global")
                row["instance_time"] = time.perf_counter() - start
                row.update(self._instance_columns(env))
                row["n_options_initial"] = reference.get("n_options_initial")
                row.update({key: reference.get(key) for key in GLOBAL_COLUMNS})
                row["global_reference"] = reference["id"]
                incumbent_rows = self._reference_incumbents(reference["id"])

            self._run_heuristic(env, settings, row, run_id, cluster_rows)
            row.update(self._comparison_columns(row, incumbent_rows))

        except Exception:
            row["error"] = traceback.format_exc(limit=3).strip().splitlines()[-1]
            if self.verbose:
                traceback.print_exc()

        # il file d'istanza si scrive una sola volta (dal primo run con il globale): è uguale per tutti i metodi
        instance_path = os.path.join(self.instances_dir, f"{instance_id}.json.gz")
        if data_to_save is not None and not os.path.isfile(instance_path):
            with gzip.open(instance_path, "wt") as f:
                json.dump(data_to_save, f)

        self._append(self.clusters_file, cluster_rows)
        if run_global:
            self._append(self.incumbents_file, incumbent_rows)
            if self._incumbents is not None:
                self._incumbents[run_id] = incumbent_rows
            self.global_references.setdefault(instance_id, row)
        with open(self.results_file, "a") as f:   # per ultimo: se la riga è presente, il run è completo
            f.write(json.dumps(row, default=_json_default) + "\n")
        self.done_ids.add(run_id)

        if self.verbose:
            print(f"{datetime.now():%d-%m-%Y %H:%M:%S}  {prefix}{run_id}  {'global+heur' if run_global else 'heur only'}  "
                  f"{settings.variant} {settings.family} q={settings.n_quadrants} off={settings.offset} r={settings.capacity_ratio} "
                  f"M={settings.max_cluster_size} part={settings.partitioner}  gap={row.get('gap')}  speedup={row.get('speedup')}"
                  f"{'  ERROR: ' + row['error'] if row['error'] else ''}")
        return run_id


    def _run_heuristic(self, env: CFL_Environment, settings: CFL_Instance_Settings, row: dict, run_id: str,
                       cluster_rows: list[dict]) -> None:
        """
        Euristica sull'istanza env (opzioni già fissate dal modello completo): partizione, cluster, repair e passo. Scrive
        in row le colonne di clustering ed euristica (k_extended_by_clusters compreso) e aggiunge a cluster_rows le righe
        dei cluster (subito dopo la partizione, come prima: restano anche se il repair fallisce con un errore).
        Usata da run() e dal flusso D10 (caps/general/regime.py).
        """
        Solver, Critical = VARIANTS[settings.variant]
        k_before_clusters = {c.id: len(c.k_facilities) for c in env.elements}
        env.solve_clusters(lambda e, cluster: Solver(e.G, cluster.elements, cluster.facilities))
        row.update(self._clustering_columns(env))
        cluster_rows.extend(self._cluster_rows(run_id, env))

        critical_resources, repair_solver, improve_solver = None, None, None
        if all(hs.status == "OPTIMAL" for hs in env.clusters_solvers):
            critical_resources = Critical(env.elements, env.facilities)
            if settings.improve and settings.repair_mode not in ("global", "elastic"):
                raise ValueError(f"il passo di miglioramento non è previsto con repair_mode '{settings.repair_mode}'")
            if not settings.improve and not settings.repair_objective:
                raise ValueError("repair_objective vale solo con il passo di miglioramento")
            if settings.improve_mode != "zone" and not settings.improve:
                raise ValueError("improve_mode vale solo con il passo di miglioramento")
            nb = dict(improve_mode=settings.improve_mode, nb_max_size=self.nb_max_size,
                      nb_target_time=self.nb_target_time)
            # cluster di ogni cliente, per le facility condivise R^sh del passo di miglioramento (I3)
            cluster_of = ({c.id: idx for idx, cluster in enumerate(env.clusters) for c in cluster.elements}
                          if settings.improve else None)
            if not critical_resources.is_initially_feasible:
                if settings.repair_mode == "components":   # workflow/specs/repair-components.md
                    cr = critical_resources
                    # solver d'appoggio (nessun rilascio) per chiudere le facility rimaste vuote dopo ogni rilascio,
                    # come fa il repair attuale
                    helper = Solver(env.G, env.elements, env.facilities, cr, initial_release=False)
                    repair_solver = Component_Repair(cr, lambda entities: Solver(
                        env.G, env.elements, env.facilities, cr, scope={c.id for c in entities}, initial_release=False),
                        after_release=helper._close_empty_facilities)
                elif settings.repair_mode in ("global", "elastic"):   # elastic: workflow/specs/repair-elastic.md (E8)
                    # improve: passo di miglioramento dopo un repair finito all'ottimo (workflow/specs/repair-improvement.md)
                    # repair_budget, improve_mode: workflow/specs/improvement-neighbourhoods.md
                    repair_solver = Solver(env.G, env.elements, env.facilities, critical_resources,
                                           repair_mode=settings.repair_mode, improve=settings.improve,
                                           cluster_of=cluster_of, repair_objective=settings.repair_objective,
                                           repair_budget=settings.repair_budget, **nb)
                else:
                    raise ValueError(f"repair_mode '{settings.repair_mode}' non valido")
                repair_solver.solve()
            elif settings.improve:
                # soluzione unita già ammissibile (I4): passo senza repair, che costruisce un modello solo se ci sono
                # facility condivise da più cluster (altrimenti la zona è vuota e la soluzione unita resta)
                improve_solver = Solver(env.G, env.elements, env.facilities, critical_resources, improve=True,
                                        cluster_of=cluster_of, **nb)
                improve_solver.run_improvement()

        row["k_extended_by_clusters"] = _changed_k(env, k_before_clusters)
        row.update(self._heuristic_columns(env, settings.variant, critical_resources, repair_solver, improve_solver))
        # M* e t* del passo a vicinati (N5 di workflow/specs/improvement-neighbourhoods.md): nella riga, fuori dall'id
        # (revisione del code-reviewer dell'11/12/2026); None con il passo a zona. Passo a finestre: solo t* (W5)
        # finestre fisse: solo M* (revisione del 16/12/2026)
        nb_run = settings.improve and settings.improve_mode in ("neighbourhood",) + FIXED_WINDOW_MODES
        row["nb_max_size"] = self.nb_max_size if nb_run else None
        row["nb_target_time"] = (self.nb_target_time if settings.improve
                                 and settings.improve_mode in ("neighbourhood", "window") else None)


    # ------------------------------------------------------------------ agganci del flusso D10 (caps/general/regime.py)

    EXTENSION_KEY = "k_extended_by_clusters"

    @staticmethod
    def _options(env: CFL_Environment) -> dict[int, int]:
        return {c.id: len(c.k_facilities) for c in env.elements}

    @staticmethod
    def _changed_options(env: CFL_Environment, reference: dict[int, int]) -> dict[int, int]:
        return _changed_k(env, reference)

    @staticmethod
    def _make_env(settings: CFL_Instance_Settings, options: dict[int, int] | None = None) -> CFL_Environment:
        # istanza generata; con options, facility candidate estese come in load_instance (pesi ricalcolati)
        env = settings.make_environment()
        if options:
            initial = {c.id: len(c.k_facilities) for c in env.elements}
            _apply_k(env, {i: k for i, k in options.items() if k != initial[i]}, refresh_option_weights=True)
        return env

    @staticmethod
    def _refresh_options(env: CFL_Environment, ids) -> None:
        _refresh_option_weights(env, ids)

    @staticmethod
    def _full_solver(env: CFL_Environment, settings: CFL_Instance_Settings):
        Solver, _ = VARIANTS[settings.variant]
        return Solver(env.G, env.elements, env.facilities)

    def _full_columns(self, env: CFL_Environment, solver) -> dict:
        return self._global_columns(env, solver)


    def _reference_incumbents(self, reference_id: str) -> list[dict]:
        if self._incumbents is None:
            self._incumbents = defaultdict(list)
            if os.path.isfile(self.incumbents_file):
                for rec in pd.read_csv(self.incumbents_file).to_dict("records"):
                    self._incumbents[rec["id"]].append(rec)
        return self._incumbents.get(reference_id, [])


    # ------------------------------------------------------------------ colonne

    @staticmethod
    def _settings_columns(settings: CFL_Instance_Settings) -> dict:
        cols = asdict(settings)   # family_params resta anche come dizionario, per poter ricostruire le impostazioni
        cols.update({f"param_{key}": value for key, value in settings.family_params.items()})
        return cols


    @staticmethod
    def _instance_columns(env: CFL_Environment) -> dict:
        total_demand = sum(c.demand for c in env.elements)
        total_capacity = sum(f.capacity for f in env.facilities)
        return {
            "n_nodes": env.G.number_of_nodes(),
            "n_clients": len(env.elements),
            "n_facilities": len(env.facilities),
            "total_demand": total_demand,
            "total_capacity": total_capacity,
            "actual_capacity_ratio": total_capacity / total_demand if total_demand else None,
            "mean_opening_cost": sum(f.activation_cost for f in env.facilities) / len(env.facilities),
            "n_options_initial": sum(len(c.k_facilities) for c in env.elements),
            # unità dei costi nella similarità e kappa_bar sulle candidate iniziali (L10 di workflow/specs/literature-instances.md)
            "sim_cost_unit": env.cost_unit,
            "mean_extra_cost": env.mean_extra_cost,
        }


    @staticmethod
    def _global_columns(env: CFL_Environment, solver) -> dict:
        ub = _attr(solver.m, "ObjVal") if solver.m is not None else None
        open_ids = []
        if solver.m is not None and (_attr(solver.m, "SolCount") or 0) > 0:
            open_ids = solver.open_facilities()
        opening = sum(f.activation_cost for f in env.facilities if f.id in set(open_ids))
        # se il modello è infeasible con le opzioni iniziali, le facility candidate vengono estese e il modello viene costruito
        # e risolto di nuovo: i tentativi infeasible fanno parte della costruzione dell'istanza, quindi il tempo del globale
        # (e con esso speedup e tempi degli incumbent) è quello dell'ULTIMO tentativo, sull'istanza definitiva.
        # Il tempo dei tentativi precedenti resta in global_infeasible_time e nelle due liste, un valore per tentativo
        last_model = solver.model_times[-1] if solver.model_times else None
        last_resolution = solver.resolution_times[-1] if solver.resolution_times else None
        return {
            "global_status": solver.status,
            "global_n_resolutions": len(solver.resolution_times),
            "global_model_time": last_model,
            "global_resolution_time": last_resolution,
            "global_time": (last_model + last_resolution) if last_model is not None and last_resolution is not None else None,
            "global_infeasible_time": sum(solver.model_times[:-1]) + sum(solver.resolution_times[:len(solver.model_times) - 1]),
            "global_model_times": list(solver.model_times),
            "global_resolution_times": list(solver.resolution_times),
            "global_time_limit": solver.time_limit,
            "global_UB": ub,
            "global_LB": _attr(solver.m, "ObjBound") if solver.m is not None else None,
            "global_mip_gap": _attr(solver.m, "MIPGap") if solver.m is not None else None,
            "global_n_incumbents": len(solver.incumbent.solutions),
            "global_n_open_facilities": len(open_ids),
            "global_opening_cost_share": opening / ub if ub else None,
        }


    @staticmethod
    def _incumbent_rows(run_id: str, solver) -> list[dict]:
        # i risolutori precedenti all'ultimo sono infeasible, quindi tutti gli incumbent vengono dall'ultima optimize():
        # il tempo viene riportato dall'inizio dell'ultimo tentativo (costruzione del suo modello inclusa), come global_time
        if not solver.incumbent.solutions:
            return []
        offset = solver.model_times[-1] if solver.model_times else 0.0
        return [{"id": run_id, "time": offset + t, "obj": obj} for t, obj in zip(solver.incumbent.times, solver.incumbent.solutions)]


    @staticmethod
    def _clustering_columns(env: CFL_Environment) -> dict:
        cols = {
            "similarity_matrix_time": env.matrix_time,
            "partition_time": env.partition_time,
            "n_clusters": len(env.clusters),
            "n_options_heuristic": sum(len(c.k_facilities) for c in env.elements),
            "min_cluster_similarity_index": min(env.cluster_similarity_indexes) if env.cluster_similarity_indexes else None,
        }
        # tetto di capacità sui pesi (P7 di workflow/specs/option-capacity-weights.md): clienti con i pesi cambiati e
        # clienti che non ci stanno nemmeno da soli (atteso 0); 0 e 0 con il tetto spento
        cols["n_capped_entities"], cols["n_capacity_unfit_entities"] = env.capacity_cap_counts()
        cols.update({name: getattr(env, name) for name in INDICATORS})
        return cols


    @staticmethod
    def _cluster_rows(run_id: str, env: CFL_Environment) -> list[dict]:
        rows = []
        for idx, (cluster, solver) in enumerate(zip(env.clusters, env.clusters_solvers)):
            rows.append({
                "id": run_id,
                "cluster": idx,
                "n_clients": len(cluster.elements),
                "n_facilities": len(cluster.facilities),
                "demand": sum(c.demand for c in cluster.elements),
                "similarity_index": env.cluster_similarity_indexes[idx],
                "congestion_index": env.cluster_congestion_indexes[idx],
                "congestion_index_absolute": env.cluster_congestion_indexes_absolute[idx],
                "congestion_ratio_max": env.cluster_congestion_ratio_max[idx],
                "status": solver.status,
                "n_resolutions": len(solver.resolution_times),
                "model_time": sum(solver.model_times),
                "resolution_time": sum(solver.resolution_times),
                "obj": solver.obj_val,
            })
        return rows


    @staticmethod
    def _heuristic_columns(env: CFL_Environment, variant: str, critical_resources, repair_solver, improve_solver=None) -> dict:
        # improve_solver: solver del passo di miglioramento senza repair (soluzione unita ammissibile, I4); con il repair
        # il passo è nel repair_solver
        cluster_time = sum(sum(hs.model_times) + sum(hs.resolution_times) for hs in env.clusters_solvers)
        cols = {
            "clusters_time": cluster_time,
            "n_clusters_not_optimal": sum(1 for hs in env.clusters_solvers if hs.status != "OPTIMAL"),
            "merge_feasible": None,
            "repair_status": None,
            "repair_n_resolutions": None,
            "repair_time": None,
            "critical_resources_time": None,
            "initial_critical_resources": None,
            "final_tolerance": None,
            "released_clients": None,
            "released_quantity": None,
            "heuristic_UB": None,
            "heuristic_LB": None,
            "heuristic_n_open_facilities": None,
            "heuristic_feasible": False,
            # repair per componenti (workflow/specs/repair-components.md, D6); None con il repair attuale
            "repair_n_components": None,
            "repair_n_merges": None,
            "repair_n_reopens": None,
            "repair_component_times": None,
            "repair_wall_time": None,
            # repair elastico (workflow/specs/repair-elastic.md, E9); None con gli altri repair
            **{key: None for key in ELASTIC_COLUMNS},
            # passo di miglioramento e ultimo repair model (workflow/specs/repair-improvement.md, I6); None con il passo
            # spento (le colonne dell'ultimo repair model valgono anche senza il passo)
            **{key: None for key in IMPROVE_COLUMNS},
            **{key: None for key in REPAIR_LAST_COLUMNS},
            # passo a vicinati e budget del repair (workflow/specs/improvement-neighbourhoods.md, N8); None altrimenti
            **{key: None for key in NEIGHBOURHOOD_COLUMNS},
            # passo a finestre (stessa spec, revisione del 12/12/2026, W5); None altrimenti
            **{key: None for key in WINDOW_COLUMNS},
            "repair_budget_exhausted": None,
        }
        time_heuristic = env.matrix_time + env.partition_time + cluster_time
        improve_bound, improve_solved = None, False

        if critical_resources is not None:
            cols["merge_feasible"] = critical_resources.is_initially_feasible
            cols["initial_critical_resources"] = critical_resources.critical_resources_per_tol[0]
            cols["critical_resources_time"] = sum(critical_resources.creation_times) + sum(critical_resources.release_times)
            time_heuristic += cols["critical_resources_time"]

            if repair_solver is not None:
                cols["repair_status"] = repair_solver.status
                cols["repair_n_resolutions"] = len(repair_solver.resolution_times)
                cols["repair_time"] = sum(repair_solver.model_times) + sum(repair_solver.resolution_times)
                if getattr(repair_solver, "repair_mode", "global") == "elastic":
                    # E9: i modelli elastici entrano nel tempo del repair (i rilasci sono già in critical_resources_time);
                    # repair_n_resolutions continua a contare solo i repair model
                    cols.update(repair_solver.elastic_columns())
                    cols["repair_time"] += sum(repair_solver.elastic_times)
                time_heuristic += cols["repair_time"]
                if isinstance(repair_solver, Component_Repair):
                    # i clienti delle componenti chiuse escono da released_units: si contano tutti quelli rilasciati almeno
                    # una volta; la quantità rilasciata non è ricostruibile e resta None
                    cols["final_tolerance"] = repair_solver.max_tol
                    cols["released_clients"] = len(repair_solver.released_ever)
                    cols["repair_n_components"] = repair_solver.n_initial_components
                    cols["repair_n_merges"] = repair_solver.n_merges
                    cols["repair_n_reopens"] = repair_solver.n_reopens
                    cols["repair_component_times"] = list(repair_solver.component_times)
                    # tempo dell'euristica: al posto di modelli e rilasci (contati sopra) il tempo totale del repair per
                    # componenti, che comprende anche ricalcolo delle componenti, chiusure e riaperture
                    cols["repair_wall_time"] = repair_solver.wall_time
                    in_repair = sum(critical_resources.creation_times[1:]) + sum(critical_resources.release_times)
                    time_heuristic += repair_solver.wall_time - in_repair - cols["repair_time"]
                else:
                    # il repair elastico non usa la tolleranza (resta quella del rilascio iniziale, 0): None
                    cols["final_tolerance"] = (None if repair_solver.repair_mode == "elastic"
                                               else critical_resources.current_tol)
                    cols["released_clients"] = len(critical_resources.released_units)
                    cols["released_quantity"] = sum(critical_resources.removed_units_by_client.values())
                    repair_lb = _attr(repair_solver.m, "ObjBound")
                    # repair senza obiettivo (I11): il suo bound non dice nulla, il bound viene solo dal passo
                    if repair_lb is not None and repair_solver.repair_objective:
                        cols["heuristic_LB"] = repair_solver.fixed_cost_before + repair_lb
                    if repair_solver.resolution_times:
                        cols["repair_last_first_solution_time"] = repair_solver.first_solution_times[-1]
                        cols["repair_last_resolution_time"] = repair_solver.resolution_times[-1]
                    if repair_solver.repair_budget is not None:
                        cols["repair_budget_exhausted"] = repair_solver.budget_exhausted

            # passo di miglioramento (workflow/specs/repair-improvement.md, I6): colonne e tempo (entità, zona, modello,
            # risoluzione) nel tempo dell'euristica; improve_ran resta None se il passo non è partito (repair non finito
            # all'ottimo, I7)
            step = improve_solver if improve_solver is not None else repair_solver
            info = step.improvement_columns() if getattr(step, "improve", False) else None
            if info is not None and info["improve_ran"] is not None:
                cols.update(info)
                if step.improve_mode in ("neighbourhood", "window") + FIXED_WINDOW_MODES:
                    cols.update(step.neighbourhood_columns())
                time_heuristic += (info["improve_model_time"] or 0) + (info["improve_resolution_time"] or 0)
                improve_bound = info["improve_bound"]
                improve_solved = bool(info["improve_ran"])

            # costo e controllo calcolati sulla soluzione effettivamente assegnata (aperture + spedizioni)
            check = _check_feasibility(env, variant)
            cols.update(check)
            repair_ok = repair_solver is None or repair_solver.status == "OPTIMAL"
            cols["heuristic_feasible"] = check["heuristic_solution_ok"] and repair_ok
            if cols["heuristic_feasible"]:
                cols["heuristic_UB"] = total_solution_cost(env.elements, env.facilities)
                if improve_solved:
                    # bound dell'ultimo modello risolto, quello del passo (I6); None se il passo si ferma al time limit
                    # prima del primo bound
                    cols["heuristic_LB"] = improve_bound
                elif repair_solver is None or isinstance(repair_solver, Component_Repair):
                    cols["heuristic_LB"] = cols["heuristic_UB"]   # componenti chiuse tutte risolte all'ottimo
            cols["heuristic_n_open_facilities"] = sum(1 for f in env.facilities if f.is_open)

        cols["heuristic_time"] = time_heuristic
        return cols


    @staticmethod
    def _comparison_columns(row: dict, incumbent_rows: list[dict]) -> dict:
        ub_h, ub_g, lb_g, t_h = row.get("heuristic_UB"), row.get("global_UB"), row.get("global_LB"), row.get("heuristic_time")
        cols = {"gap": None, "gap_vs_global_LB": None, "speedup": None, "global_UB_at_heuristic_time": None, "global_time_to_heuristic_UB": None}

        if ub_h is not None and ub_g is not None and ub_g > 0:
            cols["gap"] = 100 * (ub_h - ub_g) / ub_g
        if ub_h is not None and lb_g is not None and lb_g > 0:
            cols["gap_vs_global_LB"] = 100 * (ub_h - lb_g) / lb_g
        if t_h and row.get("global_time") is not None:
            cols["speedup"] = row["global_time"] / t_h

        if t_h is not None:
            before = [inc["obj"] for inc in incumbent_rows if inc["time"] <= t_h]
            cols["global_UB_at_heuristic_time"] = before[-1] if before else None
        if ub_h is not None:
            reached = [inc["time"] for inc in incumbent_rows if inc["obj"] <= ub_h + 1e-9]
            cols["global_time_to_heuristic_UB"] = reached[0] if reached else None
        return cols


    # ------------------------------------------------------------------ scrittura

    @staticmethod
    def _instance_data(settings: CFL_Instance_Settings, env: CFL_Environment, k_after_global: dict[int, int]) -> dict:
        if settings.is_literature:
            # al posto della copia dell'istanza (migliaia di righe di costi): riferimento al file e impronta dei suoi valori
            return {
                "settings": asdict(settings),
                "fingerprint": _instance_fingerprint(env),
                "instance_file": settings.instance_file,
                "values_sha1": _file_values_sha1(settings.instance_path),
                "k_after_global": k_after_global,
            }
        return {
            "settings": asdict(settings),
            "fingerprint": _instance_fingerprint(env),
            "clients": [[c.id, list(c.position), c.demand] for c in env.elements],
            "facilities": [[f.id, list(f.position), f.capacity, f.activation_cost] for f in env.facilities],
            "removed_nodes": [list(v) for v in sorted(set((i, j) for i in range(env.grid_side) for j in range(env.grid_side)) - set(env.G.nodes))],
            "k_after_global": k_after_global,
        }


    @staticmethod
    def _append(file_path: str, rows: list[dict]):
        if not rows:
            return
        pd.DataFrame(rows).to_csv(file_path, mode="a", index=False, header=not os.path.isfile(file_path))
