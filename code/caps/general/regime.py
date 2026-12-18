"""
Flusso D10 della prova di scala a parità di tempo (Task 11 di workflow/specs/scale-test.md), comune a CPA e CFL.

Un run ha tre fasi:
- fase 0: modello completo con PHASE0_TIME_LIMIT secondi a tentativo e SolutionLimit = 1, solo per fissare le opzioni
  dell'istanza (se è dimostrato infeasible le opzioni si estendono come sempre e si riprova); tempi fuori dal confronto;
- fase 1: euristica sulle opzioni della fase 0, che dà t_H;
- fase 2: modello completo da capo sulle stesse opzioni, con costruzione + risoluzione = max(t_H, BASE_TIME) (D9).
Se la fase 2 dimostra l'infeasibility, oppure se un cluster dell'euristica deve estendere le opzioni (il sottoproblema di
un cluster è un rilassamento del modello completo, quindi allora il modello completo con quelle opzioni è infeasible),
le opzioni del modello completo si estendono come sempre e si ricomincia dalla fase 0: il confronto usa l'ultima
euristica e l'ultimo modello completo, sulle stesse opzioni.

run_regime_isolated esegue un run in un processo figlio: il picco di memoria si misura run per run e un processo ucciso
(per esempio per memoria esaurita) lascia nel results.jsonl una riga con l'errore, invece di fermare il lotto.
"""
import gc
import gzip
import importlib
import json
import multiprocessing as mp
import os
import signal
import sys
import time
import traceback
from datetime import datetime

from utils import implementation

try:
    import resource     # solo Linux/macOS
except ImportError:
    resource = None

BASE_TIME = 1800            # tempo minimo del modello completo, costruzione compresa (D9)
PHASE0_TIME_LIMIT = 300     # time limit di ogni tentativo della fase 0
MAX_ROUNDS = 5              # giri fase 0 -> fase 2 al massimo; oltre, il run finisce con un errore


def peak_rss_gb(who: str = "self") -> float | None:
    """
    Picco di memoria residente in GB (ru_maxrss è in KB su Linux), None dove resource non c'è (Windows). È un massimo
    dall'avvio del processo: run per run solo con run_regime_isolated. who = "children": il più grande dei processi
    figli già terminati (per esempio i processi della similarità).
    """
    if resource is None:
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF if who == "self" else resource.RUSAGE_CHILDREN)
    return usage.ru_maxrss / 1024.0 ** 2


def _gurobi_attr(model, name):
    try:
        return model.getAttr(name)
    except Exception:
        return None


class RunInterrupted(Exception):
    """Run interrotto (Ctrl-C o segnale a Gurobi): non si scrive nessuna riga, così alla ripresa il run si rifà."""


def _dispose(solver) -> None:
    if solver is not None and solver.m is not None:
        solver.m.dispose()
        solver.m = None


class Regime_Mixin:
    """
    Flusso D10 per MCPA_Runner e CFL_Runner. Agganci che il runner deve dare:
    - EXTENSION_KEY: colonna con le opzioni estese dai cluster ("T_extended_by_clusters" o "k_extended_by_clusters");
    - _options(env) -> {id elemento: numero o orizzonte delle opzioni};
    - _changed_options(env, reference) -> solo gli elementi con opzioni diverse da reference;
    - _make_env(settings, options=None): istanza generata, con le opzioni date (None = quelle iniziali);
    - _refresh_options(env, ids): ricalcola impronte o pesi delle opzioni degli elementi ids (prima dell'euristica);
    - _full_solver(env, settings): solver del modello completo;
    - _full_columns(env, solver): colonne global_* del modello completo;
    - _run_heuristic(env, settings, row, run_id, cluster_rows): scrive le colonne dell'euristica in row e aggiunge le
      righe dei cluster a cluster_rows;
    più i metodi che i runner hanno già (_settings_columns, _instance_columns, _incumbent_rows, _comparison_columns,
    _instance_data, _append).
    """
    EXTENSION_KEY = None

    def run_regime(self, settings, label: str = "", machine: str | None = None, base_time: float = BASE_TIME,
                   phase0_time_limit: float = PHASE0_TIME_LIMIT, max_rounds: int = MAX_ROUNDS,
                   gurobi_params: dict | None = None) -> str:
        """
        Un run del flusso D10. gurobi_params: parametri globali di Gurobi impostati all'inizio (per esempio
        NodefileStart): valgono per tutti i modelli creati dopo nel processo, quindi vanno usati con run_regime_isolated.
        """
        run_id, instance_id = settings.run_id, settings.instance_id
        prefix = f"[{label}]  " if label else ""
        if run_id in self.done_ids:
            if self.verbose:
                print(f"{prefix}{run_id} già presente, salto")
            return run_id
        if gurobi_params:
            import gurobipy as gp
            for name, value in gurobi_params.items():
                gp.setParam(name, value)

        row = {"id": run_id, "instance_id": instance_id, **self._settings_columns(settings), "code_version": self.code_version,
               "threads": self.threads, **implementation.describe(), "started_at": datetime.now().isoformat(timespec="seconds"),
               "global_reference": run_id, "global_error": None, "error": None, self.EXTENSION_KEY: None,
               "machine": machine, "regime_base_time": base_time, "regime_phase0_time_limit": phase0_time_limit,
               "regime_gurobi_params": gurobi_params}
        # una voce per giro (fase 0) o per euristica scartata
        info = {"regime_phase0_status": [], "regime_phase0_attempts": [], "regime_phase0_times": [],
                "regime_rerun_causes": [], "regime_discarded_heuristic_times": []}
        row.update({"regime_rounds": None, "regime_global_total_time": None, "gurobi_max_mem_gb": None,
                    "heuristic_error": None})
        cluster_rows, incumbent_rows, data_to_save = [], [], None

        try:
            start = time.perf_counter()
            env = self._make_env(settings)
            row["instance_time"] = time.perf_counter() - start
            row.update(self._instance_columns(env))
            initial = self._options(env)
            footprint_options = initial      # opzioni su cui sono calcolate impronte e pesi dell'env attuale
            base_row = dict(row)             # a ogni giro la riga riparte da qui: nessuna colonna di un'euristica scartata

            for round_ in range(1, max_rounds + 1):
                row.clear()
                row.update(base_row)
                row["regime_rounds"] = round_
                # fase 0: opzioni dell'istanza
                probe = self._full_solver(env, settings)
                status0 = probe.probe_options(phase0_time_limit)
                info["regime_phase0_status"].append(status0)
                info["regime_phase0_attempts"].append(len(probe.model_times))
                info["regime_phase0_times"].append(sum(probe.model_times) + sum(probe.resolution_times))
                _dispose(probe)
                del probe
                if status0 == "INTERRUPTED":
                    raise RunInterrupted("fase 0 interrotta")
                options = self._options(env)
                self._refresh_options(env, self._changed_options(env, footprint_options).keys())

                # fase 1: euristica. Un suo errore non ferma il run: il modello completo si risolve comunque (con il
                # tempo base), perché nella sonda serve a scegliere le taglie (revisione del code-reviewer del 18/12)
                cluster_rows = []
                try:
                    self._run_heuristic(env, settings, row, run_id, cluster_rows)
                except RunInterrupted:
                    raise
                except Exception:
                    row["heuristic_error"] = traceback.format_exc(limit=3).strip().splitlines()[-1]
                    if self.verbose:
                        traceback.print_exc()
                if (any(r.get("status") == "INTERRUPTED" for r in cluster_rows)
                        or row.get("repair_status") == "INTERRUPTED"):
                    raise RunInterrupted("euristica interrotta")
                t_h = row.get("heuristic_time") if row["heuristic_error"] is None else None
                if row["heuristic_error"] is None and row[self.EXTENSION_KEY]:
                    # un cluster ha esteso le opzioni (punto A): il modello completo con queste opzioni è infeasible.
                    # Ogni estensione di un cluster aggiunge un passo a tutte le sue entità, quindi se un cluster ne ha
                    # fatte Δ il suo sottoproblema era infeasible fino a Δ - 1 passi, e con lui il modello completo (che
                    # ne è un rilassamento): le opzioni del modello completo si estendono subito di Δ passi, come
                    # di consueto (un passo per tutte le entità alla volta)
                    steps = max(int(value) - options[int(i)] for i, value in row[self.EXTENSION_KEY].items())
                    info["regime_rerun_causes"].append("clusters")
                    info["regime_discarded_heuristic_times"].append(t_h)
                    del env
                    gc.collect()
                    env = self._make_env(settings, options)
                    footprint_options = options
                    extender = self._full_solver(env, settings)
                    for _ in range(max(1, steps)):
                        if not extender._handle_infeasibility():
                            raise RuntimeError("un cluster ha esteso le opzioni ma quelle del modello completo sono esaurite")
                    del extender
                    continue
                del env
                gc.collect()

                # fase 2: modello completo da capo, con il tempo dell'euristica (il tempo base se l'euristica è fallita
                # con un errore)
                env = self._make_env(settings, options)
                footprint_options = options
                total = max(t_h or 0.0, base_time)
                full = self._full_solver(env, settings)
                try:
                    status2 = full.solve_within(total)
                except Exception:
                    # come nel runner: un errore del modello completo non ferma il run (l'euristica è già fatta)
                    row["global_error"] = traceback.format_exc(limit=3).strip().splitlines()[-1]
                    status2 = full.status
                if status2 == "INTERRUPTED":
                    raise RunInterrupted("modello completo interrotto")
                if status2 == "INFEASIBLE" and full._handle_infeasibility():
                    # opzioni estese nell'env: si riparte dalla fase 0 sulle opzioni nuove
                    info["regime_rerun_causes"].append("global")
                    info["regime_discarded_heuristic_times"].append(t_h)
                    _dispose(full)
                    del full
                    continue

                row["regime_global_total_time"] = total
                row.update(self._full_columns(env, full))
                # MaxMemUsed: picco dell'ambiente di Gurobi del processo (fase 0, euristica e modello completo insieme)
                row["gurobi_max_mem_gb"] = _gurobi_attr(full.m, "MaxMemUsed") if full.m is not None else None
                incumbent_rows = self._incumbent_rows(run_id, full)
                _dispose(full)
                del full
                data_to_save = self._instance_data(settings, env, self._changed_options(env, initial))
                if row["heuristic_error"] is None:
                    row.update(self._comparison_columns(row, incumbent_rows))
                else:
                    # niente confronto: le colonne dell'euristica sono parziali
                    row["error"] = f"euristica: {row['heuristic_error']}"
                break
            else:
                raise RuntimeError(f"opzioni ancora da estendere dopo {max_rounds} giri")

        except RunInterrupted:
            raise       # nessuna riga: alla ripresa il run si rifà
        except Exception:
            row["error"] = traceback.format_exc(limit=3).strip().splitlines()[-1]
            if self.verbose:
                traceback.print_exc()

        rounds = row["regime_rounds"] or 0
        row.update(info)
        row["regime_heuristic_reruns"] = len(info["regime_rerun_causes"])
        # fase 0 non decisa nell'ultimo giro: né una soluzione né la prova di infeasibility
        row["regime_phase0_undecided"] = (info["regime_phase0_status"][-1] not in ("SOLUTION_LIMIT", "OPTIMAL", "INFEASIBLE")
                                          if info["regime_phase0_status"] else None)
        row["regime_rounds"] = rounds or None
        row["peak_rss_gb"] = peak_rss_gb("self")
        row["peak_rss_children_gb"] = peak_rss_gb("children")

        self._write_regime_run(row, instance_id, data_to_save, cluster_rows, incumbent_rows)
        if self.verbose:
            print(self._regime_summary(settings, row, prefix))
        return run_id


    def _write_regime_run(self, row: dict, instance_id: str, data_to_save, cluster_rows: list, incumbent_rows: list):
        # come in run(): file d'istanza una sola volta, la riga dei risultati per ultima (se c'è, il run è completo)
        instance_path = os.path.join(self.instances_dir, f"{instance_id}.json.gz")
        if data_to_save is not None and not os.path.isfile(instance_path):
            with gzip.open(instance_path, "wt") as f:
                json.dump(data_to_save, f)
        self._append(self.clusters_file, cluster_rows)
        self._append(self.incumbents_file, incumbent_rows)
        with open(self.results_file, "a") as f:
            f.write(json.dumps(row, default=_json_default) + "\n")
        self.done_ids.add(row["id"])


    @staticmethod
    def _regime_summary(settings, row: dict, prefix: str) -> str:
        def fmt(value, spec):
            return format(value, spec) if isinstance(value, (int, float)) and value == value else "-"

        heur = row.get("heuristic_feasible") or row.get("heuristic_solution_ok")
        error = f"  ERROR: {row['error']}" if row.get("error") else ""
        return (f"{datetime.now():%d-%m-%Y %H:%M:%S}  {prefix}{row['id']}  q={settings.n_quadrants} "
                f"set={settings.family_params.get('offset_set', settings.offset)}  |  fase 0 {row.get('regime_phase0_status')}  "
                f"giri {row.get('regime_rounds')}  |  heur {'ok' if heur else 'FAILED'} UB {fmt(row.get('heuristic_UB'), '.1f')} "
                f"t_H {fmt(row.get('heuristic_time'), '.1f')}s  |  global {row.get('global_status') or '-'} "
                f"UB {fmt(row.get('global_UB'), '.1f')} a t_H {fmt(row.get('global_UB_at_heuristic_time'), '.1f')} "
                f"(totale {fmt(row.get('regime_global_total_time'), '.0f')}s)  |  RSS {fmt(row.get('peak_rss_gb'), '.1f')} GB"
                f"{error}")


def _json_default(o):
    # tipi numpy -> tipi Python (come nei runner)
    return o.item() if hasattr(o, "item") else str(o)


# ------------------------------------------------------------------ processo figlio

def _done_ids(results_file: str) -> set:
    if not os.path.isfile(results_file):
        return set()
    with open(results_file) as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


# uscita del figlio per un run interrotto: il padre non scrive la riga e ferma il lotto
INTERRUPTED_EXIT = 75
CHILD_TIMEOUT_HOURS = 12    # tetto all'attesa di un run (un figlio bloccato, per esempio un pool rimasto appeso)


def _child_main(runner_module: str, runner_class: str, runner_kwargs: dict, settings, run_kwargs: dict):
    # gruppo di processi proprio (Linux): il Ctrl-C del terminale arriva solo al padre, che ferma il figlio
    if hasattr(os, "setpgrp"):
        os.setpgrp()
    runner_cls = getattr(importlib.import_module(runner_module), runner_class)
    try:
        runner_cls(**runner_kwargs).run_regime(settings, **run_kwargs)
    except (RunInterrupted, KeyboardInterrupt):
        sys.exit(INTERRUPTED_EXIT)


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def _stop_child(process) -> None:
    process.terminate()
    process.join(60)
    if process.is_alive():
        process.kill()
        process.join()


def run_regime_isolated(runner_cls, runner_kwargs: dict, settings, child_timeout_hours: float = CHILD_TIMEOUT_HOURS,
                        **run_kwargs) -> str:
    """
    Un run di run_regime in un processo figlio (avviato con "spawn": il padre non condivide nulla con lui, nemmeno
    l'ambiente di Gurobi). runner_kwargs: argomenti del runner (out_dir, threads, nb_max_size, ...); run_kwargs: quelli di
    run_regime (label, machine, base_time, ...). Ritorna "skipped", "done", "failed" o "interrupted".
    Fermare il lotto: Ctrl-C oppure kill del padre (SIGTERM): il padre ferma il figlio e nessuna riga viene scritta, così
    alla ripresa il run si rifà. Un figlio ucciso da solo (per esempio per memoria esaurita) lascia una riga di errore.
    """
    results_file = os.path.join(runner_kwargs["out_dir"], "results.jsonl")
    if settings.run_id in _done_ids(results_file):
        label = run_kwargs.get("label")
        print(f"[{label}]  {settings.run_id} già presente, salto" if label else f"{settings.run_id} già presente, salto")
        return "skipped"

    started_at = datetime.now().isoformat(timespec="seconds")
    start = time.perf_counter()
    process = mp.get_context("spawn").Process(
        target=_child_main, args=(runner_cls.__module__, runner_cls.__name__, runner_kwargs, settings, run_kwargs))
    previous = signal.signal(signal.SIGTERM, _raise_interrupt)    # kill del padre: si ferma anche il figlio
    try:
        process.start()
        # attesa a intervalli brevi: Ctrl-C e SIGTERM arrivano al padre anche mentre aspetta
        deadline = time.monotonic() + child_timeout_hours * 3600
        while process.is_alive() and time.monotonic() < deadline:
            process.join(5)
        timed_out = process.is_alive()
        if timed_out:
            _stop_child(process)
    except KeyboardInterrupt:
        _stop_child(process)
        print(f"{datetime.now():%d-%m-%Y %H:%M:%S}  {settings.run_id}  interrotto: nessuna riga scritta")
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)

    if settings.run_id in _done_ids(results_file):
        return "done"
    code = process.exitcode
    if code == INTERRUPTED_EXIT and not timed_out:
        print(f"{datetime.now():%d-%m-%Y %H:%M:%S}  {settings.run_id}  interrotto nel figlio: nessuna riga scritta")
        return "interrupted"

    # nessuna riga: il figlio è stato ucciso (codice negativo su Linux, -9 di solito per memoria esaurita), ha superato
    # il tetto di attesa o è uscito con un errore fuori dal blocco protetto di run_regime
    if timed_out:
        reason = f"fermato dopo {child_timeout_hours:g} ore"
    elif code is not None and code < 0:
        reason = "ucciso (probabile memoria esaurita)"
    else:
        reason = f"uscito con codice {code}"
    # _git_version del modulo del runner (o di una sua classe base)
    modules = (importlib.import_module(c.__module__) for c in runner_cls.__mro__)
    git_version = next((m._git_version for m in modules if hasattr(m, "_git_version")), lambda: None)
    row = {"id": settings.run_id, "instance_id": settings.instance_id, **runner_cls._settings_columns(settings),
           "code_version": git_version(), "machine": run_kwargs.get("machine"), "started_at": started_at,
           "global_reference": settings.run_id, "error": f"processo del run {reason}", "regime_child_exitcode": code,
           "regime_child_wall_time": time.perf_counter() - start}
    os.makedirs(runner_kwargs["out_dir"], exist_ok=True)
    with open(results_file, "a") as f:
        f.write(json.dumps(row, default=_json_default) + "\n")
    print(f"{datetime.now():%d-%m-%Y %H:%M:%S}  {settings.run_id}  FALLITO: processo del run {reason}")
    return "failed"
