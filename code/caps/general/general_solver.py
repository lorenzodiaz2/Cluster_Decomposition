import math
from collections import Counter
import time
from functools import partial
import gurobipy as gp
from gurobipy import GRB, Model
from abc import ABC, abstractmethod
from typing import Callable

from caps.general.improvement import IMPROVE_COLUMNS, compute_zone
from caps.general.neighbourhood import NEIGHBOURHOOD_COLUMNS, Neighbourhood_Search
from caps.general.window import WINDOW_COLUMNS, Window_Plan, restrict_zone

# finestre fisse di dimensione massima M* (F1–F5 di workflow/specs/improvement-neighbourhoods.md): "fixed_window_new" mette
# in ogni finestra prima le entità non ancora viste nel giro (F5). Dopo il confronto (Task 15) ne resta una sola
FIXED_WINDOW_MODES = ("fixed_window", "fixed_window_new")
IMPROVE_MODES = ("zone", "neighbourhood", "window") + FIXED_WINDOW_MODES
# passo a finestre (W3 di workflow/specs/improvement-neighbourhoods.md): limite per finestra = WINDOW_TL_FACTOR * t*;
# la dimensione si dimezza sopra WINDOW_SLOW * t* e raddoppia sotto WINDOW_FAST * t*
WINDOW_TL_FACTOR = 10
WINDOW_SLOW = 2
WINDOW_FAST = 0.5
# miglioramento che conta per l'arresto (W4): calo del costo oltre questa frazione
WINDOW_IMPROVE_TOL = 1e-6


class Incumbent:
    def __init__(self):
        self.times = []
        self.solutions = []

def add_current_sol(model: Model, where, incumbent_obj):
    if where == GRB.Callback.MIPSOL:
        incumbent_obj.solutions.append(model.cbGet(GRB.Callback.MIPSOL_OBJ))
        incumbent_obj.times.append(time.perf_counter() - model._start_time)


# eccessi di carico del modello elastico con domanda divisibile: sotto questa soglia sono zeri numerici (sopra le
# tolleranze di Gurobi, 1e-5 sull'interezza e 1e-6 sui vincoli); con carichi interi l'eccesso si arrotonda all'intero
EPS_ELASTIC = 1e-4
REPAIR_MODES = ("global", "elastic")

# colonne dei risultati del repair elastico (E9 di workflow/specs/repair-elastic.md): una voce per ogni modello elastico;
# con gli altri repair valgono None
ELASTIC_COLUMNS = ("repair_n_elastic", "repair_elastic_times", "repair_elastic_status", "repair_elastic_objs",
                   "repair_elastic_gaps", "repair_elastic_n_violated", "repair_elastic_sum_d", "repair_elastic_released",
                   "repair_elastic_uncovered")


class General_Solver(ABC):
    # True se i carichi delle risorse sono interi (CPA, SS-CFL): l'eccesso del modello elastico si arrotonda all'intero
    INTEGRAL_LOADS = False

    def __init__(
        self,
        time_limit: int,
        verbose: bool,
        repair_mode: str = "global",
        improve: bool = False,
        repair_objective: bool = True,
        repair_budget: float | None = None,
        improve_mode: str = "zone",
        nb_max_size: float | None = None,
        nb_target_time: float | None = None
    ):
        self.m = None
        self.obj_val = None     # valore della soluzione, salvato da release_model
        self.status = None
        self.time_limit = time_limit
        self.model_times = []
        self.resolution_times = []
        self.first_solution_times = []     # per ogni modello risolto: secondi alla prima soluzione (None se nessuna)
        self.output_flag = 1 if verbose else 0
        self.gap = None
        self.incumbent = Incumbent()
        # SolutionLimit di Gurobi; None = nessun limite. Lo usa solo la fase 0 del flusso D10 (probe_options)
        self.solution_limit = None

        # repair elastico (workflow/specs/repair-elastic.md): con "global" il repair alza la tolleranza come sempre, con
        # "elastic" dopo un repair model infeasible risolve il modello elastico e rilascia solo dove serve
        if repair_mode not in REPAIR_MODES:
            raise ValueError(f"repair_mode '{repair_mode}' non valido (ammessi: {REPAIR_MODES})")
        self.repair_mode = repair_mode
        # una voce per ogni modello elastico risolto (E9): i repair model restano contati in model_times e resolution_times
        self.elastic_times: list[float] = []          # costruzione + soluzione del modello elastico
        self.elastic_status: list[str] = []
        self.elastic_objs: list[float | None] = []    # Σ τ della soluzione usata
        self.elastic_gaps: list[float | None] = []
        self.elastic_n_violated: list[int] = []       # risorse con d_r > 0
        self.elastic_sum_d: list[float] = []          # Σ d_r
        self.elastic_released: list[float] = []       # unità (CPA) o quantità di domanda (CFL) rilasciate nel giro
        self.elastic_uncovered: list[int] = []        # risorse con d_r > 0 senza nulla da rilasciare (atteso 0, per E2)

        # passo di miglioramento dopo il repair (workflow/specs/repair-improvement.md): con improve = True, dopo un repair
        # finito all'ottimo (I7) si risolve un modello in più; il suo modello resta in m_improve, self.m resta il repair
        # model e self.status il suo stato
        self.improve = improve
        self.m_improve = None
        self.improve_zone = None
        self.improve_info: dict = {key: None for key in IMPROVE_COLUMNS}

        # metodo finale (I11 di workflow/specs/repair-improvement.md), solo con il passo: con repair_objective = False i
        # repair model hanno obiettivo nullo, il loro compito è solo dimostrare che esiste una soluzione ammissibile con i
        # rilasci fatti (Gurobi si ferma alla prima); il modello elastico non cambia
        if not improve and not repair_objective:
            raise ValueError("il repair senza obiettivo vale solo con il passo di miglioramento")
        self.repair_objective = repair_objective

        # budget del ciclo del repair (N1 di workflow/specs/improvement-neighbourhoods.md): con repair_budget = B secondi,
        # tutti i repair model e i modelli elastici insieme hanno al più B secondi dall'inizio di solve(); ognuno riceve
        # come time limit il minimo tra time_limit e il tempo che resta. Se il budget finisce senza una soluzione
        # ammissibile il repair si ferma (stato TIME_LIMIT, budget_exhausted vero) e il run è fallito. None = nessun limite
        # complessivo, come prima. Il passo di miglioramento non rientra in questo budget
        if repair_budget is not None and repair_budget <= 0:
            raise ValueError("repair_budget deve essere positivo o None")
        self.repair_budget = repair_budget
        self.budget_exhausted = False
        self._solve_start = None

        # tipo di passo (workflow/specs/improvement-neighbourhoods.md): "zone" = passo con la zona esatta
        # (repair-improvement.md), "neighbourhood" = passo a vicinati (caps/general/neighbourhood.py), con tetto M* e tempo
        # obiettivo t* dello stress test (N5) e budget del passo = time_limit (N1); "window" = passo a finestre (revisione
        # del 12/12/2026, caps/general/window.py), con t* (W3) e budget del passo = time_limit; FIXED_WINDOW_MODES = finestre
        # fisse di dimensione massima M* (revisione del 16/12/2026, F1–F4), senza t*
        if improve_mode not in IMPROVE_MODES:
            raise ValueError(f"improve_mode '{improve_mode}' non valido (ammessi: {IMPROVE_MODES})")
        if improve_mode == "neighbourhood" and (nb_max_size is None or nb_target_time is None):
            raise ValueError("il passo a vicinati richiede nb_max_size (M*) e nb_target_time (t*)")
        if improve_mode == "window" and (nb_target_time is None or nb_target_time <= 0):
            raise ValueError("il passo a finestre richiede nb_target_time (t*) positivo")
        if improve_mode in FIXED_WINDOW_MODES and (nb_max_size is None or nb_max_size <= 0):
            raise ValueError("il passo a finestre fisse richiede nb_max_size (M*) positivo")
        self.improve_mode = improve_mode
        self.nb_max_size = nb_max_size
        self.nb_target_time = nb_target_time
        self.nb_info: dict = {key: None for key in NEIGHBOURHOOD_COLUMNS + WINDOW_COLUMNS}
        self.nb_search = None
        self._cluster_costs: dict | None = None     # {entità: costo nella soluzione del suo cluster}, per F4


    def _budget_left(self) -> float:
        """Secondi che restano del budget del repair (infinito senza budget o prima di solve())."""
        if self.repair_budget is None or self._solve_start is None:
            return math.inf
        return self.repair_budget - (time.perf_counter() - self._solve_start)

    def _model_time_limit(self) -> float:
        """Time limit del prossimo repair model o modello elastico: time_limit, ridotto al budget che resta (N1)."""
        if self.repair_budget is None:
            return self.time_limit                      # come prima del budget (anche time_limit = None)
        left = max(0.0, self._budget_left())
        return left if self.time_limit is None else min(self.time_limit, left)


    def solve(self):
        self._solve_start = time.perf_counter()
        self._set_model()
        self._optimize_model()
        stopped_by_budget = False
        while self.status == "INFEASIBLE":
            if self._budget_left() <= 0:
                stopped_by_budget = True
                break
            changed = self._handle_infeasibility()
            if not changed:
                break
            if self._budget_left() <= 0:
                stopped_by_budget = True
                break
            self._set_model()
            self._optimize_model()
        if self.status != "OPTIMAL" and (stopped_by_budget
                                         or (self.status == "TIME_LIMIT" and self._budget_left() <= 0)):
            # N1: budget finito senza una soluzione ammissibile (ciclo fermato dal budget, o ultimo modello fermato al
            # suo time limit ridotto): il repair finisce al time limit e il run è fallito. Se il repair si ferma per un
            # altro motivo (niente da rilasciare) lo stato resta il suo (revisione del code-reviewer dell'11/12/2026)
            self.status = "TIME_LIMIT"
            self.budget_exhausted = True
        self._assign_solutions()
        if not self.repair_objective and self.status == "OPTIMAL":
            # I11: senza obiettivo il repair può attivare risorse che restano senza carico (nel CFL aprire una facility non
            # costa nulla): si disattivano, senza perdere l'ammissibilità e senza aumentare il costo (revisione del
            # code-reviewer del 05/12/2026)
            self._deactivate_unused()
        if self.improve and self.status == "OPTIMAL":
            self.run_improvement()


    # ------------------------------------------------------------------ flusso D10 (Task 11 di workflow/specs/scale-test.md)

    def _optimize_without_solution_ok(self):
        """
        _optimize_model che accetta un modello fermato senza soluzioni: lì Gurobi non dà MIPGap e _optimize_model
        solleverebbe un errore dopo aver registrato tempi e stato. Gli altri errori passano.
        """
        try:
            self._optimize_model()
        except gp.GurobiError:
            if self.m.SolCount > 0 or self.m.Status not in (GRB.TIME_LIMIT, GRB.INTERRUPTED):
                raise
            self.gap = None

    def probe_options(self, time_limit: float) -> str:
        """
        Fase 0 di D10, solo per il modello completo: fissa le opzioni dell'istanza. Ogni tentativo ha time_limit secondi
        e si ferma alla prima soluzione (SolutionLimit = 1); se il modello è dimostrato infeasible le opzioni si estendono
        come in solve() e si riprova. Stato finale: SOLUTION_LIMIT o OPTIMAL (ammissibile), INFEASIBLE (opzioni
        esaurite), TIME_LIMIT (non deciso). Non assegna soluzioni agli elementi.
        """
        if self.critical_resources:
            raise ValueError("probe_options vale solo per il modello completo")
        self.time_limit = time_limit
        self.solution_limit = 1
        self._set_model()
        self._optimize_without_solution_ok()
        while self.status == "INFEASIBLE" and self._handle_infeasibility():
            self._set_model()
            self._optimize_without_solution_ok()
        return self.status

    def solve_within(self, total_time: float) -> str:
        """
        Fase 2 di D10, solo per il modello completo: un solo modello, con costruzione + risoluzione = total_time (time
        limit di risoluzione = total_time meno la costruzione). Nessuna estensione delle opzioni: se il modello è
        infeasible lo stato resta INFEASIBLE e decide il chiamante. Non assegna soluzioni agli elementi.
        """
        if self.critical_resources:
            raise ValueError("solve_within vale solo per il modello completo")
        self._set_model()
        self.time_limit = max(0.0, total_time - self.model_times[-1])
        self._optimize_without_solution_ok()
        return self.status


    def release_model(self) -> None:
        """
        Libera il modello di Gurobi quando non serve più (Task 14 di workflow/specs/improvement-neighbourhoods.md): i
        cluster si liberano appena risolti, così in memoria c'è un solo modello di cluster alla volta. Prima salva il
        valore della soluzione (None se non c'è); stato e tempi restano nel solver. I solver dei problemi lasciano anche
        variabili e indici del modello.
        """
        if self.m is None:
            return
        self.obj_val = self.m.ObjVal if self.m.SolCount > 0 else None
        self.m.dispose()
        self.m = None


    # ------------------------------------------------------------------ passo di miglioramento

    def run_improvement(self):
        """
        Passo di miglioramento (Capitolo 3 di workflow/specs/repair-elastic-esempio.tex) sulla soluzione attuale, che deve
        essere ammissibile: domanda bloccata e zona (parte comune), poi il modello finale del problema sulle entità della
        zona, con la soluzione attuale come prima soluzione (I1) e gli stessi parametri del repair model (I5). Se la zona
        è vuota non si costruisce nessun modello. Si può chiamare anche senza repair (soluzione unita ammissibile, I4).
        Con improve_mode = "neighbourhood" esegue invece il passo a vicinati, con "window" e FIXED_WINDOW_MODES quello a finestre.
        """
        if self.improve_mode == "neighbourhood":
            return self.run_neighbourhood_improvement()
        if self.improve_mode == "window" or self.improve_mode in FIXED_WINDOW_MODES:
            return self.run_window_improvement()
        info = self.improve_info
        start = time.perf_counter()     # improve_model_time comprende entità, zona e costruzione del modello
        entities = self._improvement_entities()
        zone = compute_zone(entities, self._option_resources, self._activation_cost_function())
        self.improve_zone = zone                    # per i controlli
        start_cost = self._current_cost()
        info.update({"improve_ran": False, "improve_n_shared_resources": len(zone.shared),
                     "improve_blocked_units": zone.blocked_demand, "improve_zone_entities": len(zone.entities),
                     "improve_zone_resources": len(zone.resources), "improve_obj_start": start_cost,
                     "improve_obj": start_cost, "improve_units_moved": 0, "improve_units_down": 0,
                     "improve_activations_closed": 0, "improve_activations_opened": 0})
        if not zone.entities:
            info["improve_model_time"] = time.perf_counter() - start
            return

        m = gp.Model("improve")
        m.Params.OutputFlag = self.output_flag
        frozen_cost = self._set_improvement_model(m, entities, zone)
        self.m_improve = m
        info["improve_ran"] = True
        info["improve_model_time"] = time.perf_counter() - start

        start = time.perf_counter()
        m.Params.TimeLimit = self.time_limit
        incumbent = Incumbent()
        m._start_time = time.perf_counter()
        m.optimize(partial(add_current_sol, incumbent_obj=incumbent))
        info["improve_resolution_time"] = time.perf_counter() - start
        status_map = {GRB.OPTIMAL: "OPTIMAL", GRB.TIME_LIMIT: "TIME_LIMIT", GRB.INFEASIBLE: "INFEASIBLE",
                      GRB.INTERRUPTED: "INTERRUPTED", GRB.SUBOPTIMAL: "SUBOPTIMAL"}
        info["improve_status"] = status_map.get(m.Status, str(m.Status))
        # quando arriva la soluzione migliore (I6): la prima soluzione con il valore finale (Gurobi può segnalare più
        # soluzioni con lo stesso valore, anche alla fine); la soluzione di partenza può non passare dal callback: allora 0
        info["improve_time_to_best"] = 0.0
        if m.SolCount > 0:
            best = m.ObjVal
            hits = [t for t, obj in zip(incumbent.times, incumbent.solutions) if abs(obj - best) <= 1e-6 * max(1.0, abs(best))]
            info["improve_time_to_best"] = hits[0] if hits else 0.0
        if m.SolCount > 0:
            # bound non finito (passo fermato dal time limit prima del primo bound): nessun bound
            if math.isfinite(m.ObjBound):
                info["improve_bound"] = frozen_cost + m.ObjBound
            # la soluzione del passo si assegna solo se non costa più di quella di partenza: può succedere solo se Gurobi
            # ha scartato la soluzione di partenza (valori continui appena fuori tolleranza) e si è fermato al time limit
            # su una peggiore; allora resta la soluzione di partenza (improve_obj = improve_obj_start)
            if frozen_cost + m.ObjVal <= start_cost + 1e-6 * max(1.0, abs(start_cost)):
                info.update(self._assign_improvement(m, entities, zone))
                info["improve_obj"] = self._current_cost()

    def run_neighbourhood_improvement(self):
        """
        Passo a vicinati (workflow/specs/improvement-neighbourhoods.md) sulla soluzione attuale, che deve essere
        ammissibile. Colonne di sempre con lo stesso significato (N8): improve_model_time = tempo del passo fuori da
        Gurobi (guadagni, vicinati, costruzione dei modelli, N9.2), improve_resolution_time = somma dei tempi dei
        sottoproblemi, così la loro somma è il tempo del passo; improve_status = "LOCAL_OPTIMUM" o "TIME_LIMIT" (budget);
        nessun bound. Le colonne nuove sono in nb_info.
        """
        info = self.improve_info
        start = time.perf_counter()
        start_cost = self._current_cost()
        search = Neighbourhood_Search(self._nb_entities(), self._option_resources, self._nb_capacity,
                                      self.nb_max_size, self.nb_target_time, budget=self.time_limit,
                                      activation_cost=self._activation_cost_function(), is_active=self._nb_is_active,
                                      output_flag=self.output_flag)
        self.nb_search = search
        if abs(search.cost() - start_cost) > 1e-6 * max(1.0, abs(start_cost)):
            raise RuntimeError(f"passo a vicinati: costo delle entità {search.cost()} diverso dalla soluzione {start_cost}")
        changes = Counter()

        def apply(assignment, activations):
            changes.update(self._nb_apply(assignment, activations))

        final = search.run(apply)
        total = time.perf_counter() - start
        end_cost = self._current_cost()
        if abs(final - end_cost) > 1e-6 * max(1.0, abs(end_cost)):
            raise RuntimeError(f"passo a vicinati: costo del passo {final} diverso dalla soluzione assegnata {end_cost}")
        info.update({"improve_ran": bool(search.sizes), "improve_obj_start": start_cost, "improve_obj": end_cost,
                     "improve_status": "TIME_LIMIT" if search.stop_reason == "budget" else "LOCAL_OPTIMUM",
                     "improve_model_time": total - search.solve_time, "improve_resolution_time": search.solve_time,
                     "improve_time_to_best": search.time_to_best, "improve_bound": None,
                     "improve_units_moved": changes["moved"], "improve_units_down": changes["down"],
                     "improve_activations_closed": changes["closed"], "improve_activations_opened": changes["opened"]})
        self.nb_info = search.columns()

    def run_window_improvement(self):
        """
        Passo a finestre (workflow/specs/improvement-neighbourhoods.md, W1–W6) sulla soluzione attuale, che deve essere
        ammissibile. Zona, domanda bloccata, opzioni utilizzabili e soglie si calcolano una volta, sulla soluzione del
        repair (W1). Si parte dalla zona intera con limite 10t*; se non arriva all'ottimo si passa a finestre più piccole
        (W2, W3) finché un giro non migliora, una finestra con tutta la zona arriva all'ottimo o finisce il budget del
        passo (= time_limit, N1) (W4). Colonne di sempre con lo stesso significato, come il passo a vicinati:
        improve_model_time = tempo fuori da Gurobi, improve_resolution_time = somma dei tempi delle finestre; unità e
        attivazioni cambiate contate alla fine rispetto alla soluzione del repair (W5). Colonne nuove in nb_info.

        Con improve_mode in FIXED_WINDOW_MODES (F1–F5 della stessa spec) ogni finestra ha al massimo peso M*: la zona intera si
        risolve solo se sta in M*, la dimensione non cambia mai e l'unico limite di tempo è il budget del passo. L'ordine
        delle entità si ricalcola all'inizio di ogni giro con il danno = costo attuale − costo nella soluzione del cluster.
        """
        fixed = self.improve_mode in FIXED_WINDOW_MODES
        new_first = self.improve_mode == "fixed_window_new"       # F5
        info = self.improve_info
        step_start = time.perf_counter()
        entities = self._improvement_entities()
        zone = compute_zone(entities, self._option_resources, self._activation_cost_function())
        self.improve_zone = zone
        start_cost = self._current_cost()
        info.update({"improve_ran": False, "improve_n_shared_resources": len(zone.shared),
                     "improve_blocked_units": zone.blocked_demand, "improve_zone_entities": len(zone.entities),
                     "improve_zone_resources": len(zone.resources), "improve_obj_start": start_cost,
                     "improve_obj": start_cost, "improve_units_moved": 0, "improve_units_down": 0,
                     "improve_activations_closed": 0, "improve_activations_opened": 0, "improve_bound": None})
        sizes, sub_times = [], []
        n_improving = n_sub_tl = n_passes = n_restored = 0
        solve_time = time_to_best = 0.0
        stop = None
        if zone.entities:
            snapshot = self._improvement_snapshot(entities, zone)
            if fixed:
                self._prepare_windows(entities, zone)
            plan = Window_Plan(entities, zone, self._option_resources, self._entity_weight)
            t_star = self.nb_target_time
            size = cap = self.nb_max_size if fixed else plan.total_weight
            covered, pass_improved = set(), False
            cost = start_cost
            info["improve_ran"] = True
            while True:
                left = self.time_limit - (time.perf_counter() - step_start)
                if left <= 0:
                    stop = "budget"
                    break
                whole = size >= plan.total_weight
                if fixed and not covered:
                    # F4: nuovo giro, danno ricalcolato sulla soluzione attuale
                    now = self._entity_costs()
                    plan.update_order({k: now[k] - self._cluster_costs[k] for k in plan.keys})
                    # carico e costo di tutta la soluzione: si calcolano qui e poi si aggiornano solo con i cambi della
                    # finestra; rifarli a ogni giro evita che gli arrotondamenti si sommino (MS-CFL)
                    self._start_window_load()
                    cost = self._current_cost()
                if whole:
                    window = list(plan.keys)
                else:
                    window = plan.window(plan.first_uncovered(covered), size, covered if new_first else frozenset())
                sub = restrict_zone(zone, window)
                m = gp.Model("improve_window")
                m.Params.OutputFlag = self.output_flag
                frozen_cost = (self._set_window_model(m, sub, cost) if fixed
                               else self._set_improvement_model(m, entities, sub))
                left = self.time_limit - (time.perf_counter() - step_start)
                if left <= 0:
                    stop = "budget"
                    break
                m.Params.TimeLimit = left if fixed else min(WINDOW_TL_FACTOR * t_star, left)
                t0 = time.perf_counter()
                m.optimize()
                t = time.perf_counter() - t0
                solve_time += t
                sizes.append(sum(plan.weight[k] for k in window))
                sub_times.append(t)
                hit_tl = m.Status == GRB.TIME_LIMIT
                n_sub_tl += hit_tl
                improved = False
                tol = WINDOW_IMPROVE_TOL * max(1.0, abs(cost))
                # come il passo a zona: si assegna se non costa più della soluzione attuale (N9.3: altrimenti resta quella)
                if m.SolCount > 0 and frozen_cost + m.ObjVal <= cost + tol:
                    state = self._window_state(entities, sub)
                    self._assign_improvement(m, entities, sub)
                    new_cost = cost + self._window_cost_change(state) if fixed else self._current_cost()
                    if new_cost > cost + tol:
                        # costo vero sopra quello del modello (residui numerici di Gurobi, per esempio una facility con
                        # z quasi nullo e spedizioni minime nel MS-CFL): si torna alla soluzione di prima e la finestra
                        # non migliora (N9.3; revisione del code-reviewer del 12/12/2026)
                        self._window_restore(state)
                        new_cost = self._current_cost()
                        if abs(new_cost - cost) > tol:
                            raise RuntimeError(f"passo a finestre: ritorno alla soluzione di prima non riuscito "
                                               f"({cost} -> {new_cost})")
                        n_restored += 1
                    elif new_cost < cost - tol:
                        improved = True
                        n_improving += 1
                        time_to_best = time.perf_counter() - step_start
                    cost = new_cost
                    if fixed:
                        self._update_window_load(state)       # niente da aggiornare se si è tornati indietro
                if whole and m.Status == GRB.OPTIMAL:
                    stop = "zone_optimal"
                    if math.isfinite(m.ObjBound):
                        info["improve_bound"] = frozen_cost + m.ObjBound
                    break
                if whole and not fixed:
                    covered, pass_improved = set(), False     # zona intera non all'ottimo: nuovo giro (W4)
                else:
                    covered.update(window)
                    pass_improved = pass_improved or improved
                    if len(covered) == len(plan.keys):
                        n_passes += 1
                        if not pass_improved:
                            # finestre fisse: una finestra si ferma per tempo solo quando finisce il budget del passo
                            stop = "budget" if fixed and hit_tl else "no_improvement"
                            break
                        covered, pass_improved = set(), False
                if fixed:
                    continue        # F1: la dimensione resta M*
                # W3: dimensione adattata al tempo; dopo un limite di tempo non si torna sopra la metà di quella dimensione
                used = min(size, plan.total_weight)
                if hit_tl or whole:
                    # zona intera non all'ottimo (limite o altro stato): si passa comunque a finestre più piccole
                    cap = size = max(1.0, used / 2)
                elif t > WINDOW_SLOW * t_star:
                    size = max(1.0, used / 2)
                elif t < WINDOW_FAST * t_star:
                    size = min(cap, used * 2)
            info.update(self._improvement_moves(entities, zone, snapshot))
        total = time.perf_counter() - step_start
        end_cost = self._current_cost()
        status = {"zone_optimal": "OPTIMAL", "no_improvement": "NO_IMPROVEMENT", "budget": "TIME_LIMIT"}.get(stop)
        info.update({"improve_obj": end_cost, "improve_status": status, "improve_model_time": total - solve_time,
                     "improve_resolution_time": solve_time, "improve_time_to_best": time_to_best})
        ordered_sizes, ordered_times = sorted(sizes), sorted(sub_times)
        self.nb_info = {
            "improve_n_subproblems": len(sizes), "improve_n_improving": n_improving, "improve_n_sub_time_limit": n_sub_tl,
            "improve_size_min": ordered_sizes[0] if sizes else None,
            "improve_size_median": ordered_sizes[len(sizes) // 2] if sizes else None,
            "improve_size_max": ordered_sizes[-1] if sizes else None,
            "improve_sub_time_median": ordered_times[len(sizes) // 2] if sizes else None,
            "improve_sub_time_max": ordered_times[-1] if sizes else None,
            "improve_n_seeds_entity": None, "improve_n_seeds_activation": None, "improve_stop_reason": stop,
            "improve_n_passes": n_passes, "improve_n_restored": n_restored}

    def _entity_weight(self, entity) -> float:
        """Peso di un'entità (Improvement_Entity) per la dimensione delle finestre, come nel limite M dei cluster (W2.3)."""
        return 1

    def _entity_costs(self) -> dict:
        """
        Finestre fisse (F4): {key: costo che l'entità paga adesso per la sua domanda}, senza costi di attivazione. I solver
        dei problemi lo salvano in _cluster_costs prima del primo rilascio: è il costo nella soluzione dei cluster.
        """
        raise NotImplementedError

    def _prepare_windows(self, entities, zone) -> None:
        """Finestre fisse: prima della prima finestra, prepara una volta sola i dati che non cambiano durante il passo."""
        raise NotImplementedError

    def _set_window_model(self, m, zone, current_cost: float) -> float:
        """
        Finestre fisse: lo stesso modello di _set_improvement_model su una finestra (zone), costruito in blocco
        (caps/general/block_model.py) con i dati di _prepare_windows e il carico attuale. current_cost = costo della
        soluzione attuale. Ritorna il costo della parte ferma.
        """
        raise NotImplementedError

    def _start_window_load(self) -> None:
        """
        Finestre fisse: calcola il carico di ogni risorsa nella soluzione attuale. Il carico fermo di una
        finestra è questo meno quello delle sue unità libere, senza riscorrere tutte le entità della zona.
        """
        raise NotImplementedError

    def _update_window_load(self, state) -> None:
        """Finestre fisse: aggiorna il carico con le entità cambiate rispetto a state (_window_state)."""
        raise NotImplementedError

    def _window_cost_change(self, state) -> float:
        """Finestre fisse: costo attuale meno costo in state (_window_state), attivazioni comprese."""
        raise NotImplementedError

    def _improvement_snapshot(self, entities, zone):
        """
        Passo a finestre: prima della prima finestra, salva quello che serve per W6 (unità bloccate, costi del repair) e
        per contare i cambi alla fine (_improvement_moves).
        """
        raise NotImplementedError

    def _improvement_moves(self, entities, zone, snapshot) -> dict:
        """Passo a finestre: unità mosse e scese, attivazioni chiuse e aperte alla fine, rispetto alla soluzione del repair."""
        raise NotImplementedError

    def _window_state(self, entities, zone):
        """Passo a finestre: stato delle entità della finestra (zone) e delle attivazioni, per _window_restore."""
        raise NotImplementedError

    def _window_restore(self, state) -> None:
        """Passo a finestre: rimette la soluzione salvata da _window_state."""
        raise NotImplementedError

    def _nb_entities(self) -> list:
        """Le entità del problema come NB_Entity (caps/general/neighbourhood.py), soluzione attuale."""
        raise NotImplementedError

    def _nb_capacity(self, resource) -> float:
        """Capacità della risorsa."""
        raise NotImplementedError

    def _nb_is_active(self, resource) -> bool:
        """Stato attuale di una risorsa con costo di attivazione (solo nei problemi che li hanno)."""
        raise NotImplementedError

    def _nb_apply(self, assignment: dict, activations: dict) -> Counter:
        """
        Porta sulle unità un sottoproblema accettato dal passo a vicinati: assegnazione {key: Counter(opzione: unità)}
        delle entità del vicinato e attivazioni cambiate {risorsa: attiva}; ritorna i cambi: "moved" (unità che cambiano
        opzione), "down" (unità su un'opzione che costa meno), "closed", "opened".
        """
        raise NotImplementedError

    def neighbourhood_columns(self) -> dict:
        """
        Colonne nuove del passo a vicinati e del passo a finestre (NEIGHBOURHOOD_COLUMNS + WINDOW_COLUMNS); None con il
        passo a zona.
        """
        return {key: self.nb_info.get(key) for key in NEIGHBOURHOOD_COLUMNS + WINDOW_COLUMNS}

    def improvement_columns(self) -> dict:
        """Colonne dei risultati del passo di miglioramento (IMPROVE_COLUMNS), nello stesso ordine."""
        return {key: self.improve_info.get(key) for key in IMPROVE_COLUMNS}

    def _improvement_entities(self) -> list:
        """Le entità del problema come Improvement_Entity (caps/general/improvement.py), soluzione attuale."""
        raise NotImplementedError

    def _option_resources(self, entity, option) -> set:
        """R(o): risorse dell'opzione `option` dell'entità (Improvement_Entity)."""
        raise NotImplementedError

    def _activation_cost_function(self):
        """f_r come funzione della risorsa; None se il problema non ha costi di attivazione (R^sh vuoto)."""
        return None

    def _current_cost(self) -> float:
        """Costo della soluzione attualmente assegnata alle unità."""
        raise NotImplementedError

    def _set_improvement_model(self, m, entities, zone) -> float:
        """
        Variabili, vincoli, obiettivo e soluzione di partenza del modello finale nel modello m (eq. zone:obj-zone:dom).
        Ritorna il costo della parte ferma (costante fuori dall'obiettivo), per riportare il bound al costo totale.
        """
        raise NotImplementedError

    def _assign_improvement(self, m, entities, zone) -> dict:
        """Riassegna la soluzione del modello finale alle unità; ritorna le colonne dei cambi (unità mosse, scese, attivazioni)."""
        raise NotImplementedError


    def _set_model(self):
        start = time.perf_counter()

        self.m = gp.Model("model")
        self.m.Params.OutputFlag = self.output_flag

        self._build_model()
        if not self.repair_objective:
            self.m.setObjective(gp.LinExpr(), GRB.MINIMIZE)     # I11: obiettivo nullo

        self.model_times.append(time.perf_counter() - start)


    @abstractmethod
    def _build_model(self) -> None:
        """
        Variabili, vincoli e obiettivo in self.m, in blocco (caps/general/block_model.py): modello completo o di un cluster senza
        risorse critiche, modello di riparazione con le risorse critiche.
        """
        raise NotImplementedError

    def _optimize_model(self):
        start = time.perf_counter()
        self.m.Params.TimeLimit = self._model_time_limit()
        if self.solution_limit is not None:
            self.m.Params.SolutionLimit = self.solution_limit
        callback = partial(add_current_sol, incumbent_obj=self.incumbent)
        n_before = len(self.incumbent.times)
        self.m._start_time = time.perf_counter()
        self.m.optimize(callback)
        self.resolution_times.append(time.perf_counter() - start)
        # prima soluzione di questo modello (I6 di workflow/specs/repair-improvement.md: colonne repair_last_*); None se
        # non ne ha trovate
        self.first_solution_times.append(self.incumbent.times[n_before] if len(self.incumbent.times) > n_before else None)

        status_map = {
            GRB.OPTIMAL: "OPTIMAL",
            GRB.TIME_LIMIT: "TIME_LIMIT",
            GRB.INFEASIBLE: "INFEASIBLE",
            GRB.INTERRUPTED: "INTERRUPTED",
            GRB.SUBOPTIMAL: "SUBOPTIMAL",
            GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",
        }
        self.status = status_map.get(self.m.Status, str(self.m.Status))
        self.gap = self.m.MIPGap if self.status != "INFEASIBLE" else None


    # ------------------------------------------------------------------ repair elastico

    def _handle_infeasibility_elastic(self) -> bool:
        """
        Un giro del repair elastico (workflow/specs/repair-elastic.md), dopo un repair model infeasible: modello elastico
        (E1-E3) e rilascio mirato (E4, E8). Ritorna False se il repair deve fermarsi.
        """
        cr = self.critical_resources
        d, status, obj, gap = self._solve_elastic_model()
        if not d:
            # E7: nessuna soluzione del modello elastico (time limit): il repair fallisce come quando ci arriva il repair
            # model. Una soluzione senza eccessi non dovrebbe esistere (il repair model era infeasible): stato a parte
            self.status = status if d is None else "ELASTIC_NO_VIOLATION"
            self._log_elastic_round(obj, gap, {}, 0, 0)
            return False
        before = cr.released_amount()
        uncovered = cr.release_by_violation(d)
        self._after_elastic_release()
        released = cr.released_amount() - before
        self._log_elastic_round(obj, gap, d, released, uncovered)
        return released > EPS_ELASTIC

    def _solve_elastic_model(self):
        """
        Modello elastico: gli stessi vincoli del repair model, con una variabile 0 ≤ τ_r ≤ λ_r^fix a destra di ogni vincolo
        di capacità (E2), e obiettivo min Σ τ_r. Stessi parametri di Gurobi del repair model (E9). Ritorna
        ({risorsa: d_r}, stato, Σ τ, gap), con d_r = carico riassegnato − ρ_r calcolato dalle x della soluzione e non letto
        da τ_r (E3); il dizionario è None se il modello non ha una soluzione da usare.
        """
        start = time.perf_counter()
        m = gp.Model("elastic")
        m.Params.OutputFlag = self.output_flag
        m.Params.TimeLimit = self._model_time_limit()
        excess_by_resource = self._build_elastic_model(m)
        m.optimize()

        status_map = {GRB.OPTIMAL: "OPTIMAL", GRB.TIME_LIMIT: "TIME_LIMIT", GRB.INFEASIBLE: "INFEASIBLE",
                      GRB.INTERRUPTED: "INTERRUPTED", GRB.SUBOPTIMAL: "SUBOPTIMAL"}
        status = status_map.get(m.Status, str(m.Status))
        d, obj, gap = None, None, None
        if m.SolCount > 0:
            d = {}
            for r, excess in excess_by_resource():
                if self.INTEGRAL_LOADS:
                    # carichi interi: le x di Gurobi possono scostarsi dall'intero di circa 1e-5 (revisione del
                    # code-reviewer): si arrotonda, così il rumore numerico non diventa un rilascio
                    excess = round(excess)
                    if excess >= 1:
                        d[r] = excess
                elif excess > EPS_ELASTIC:
                    d[r] = excess
            obj = m.ObjVal
            try:
                gap = m.MIPGap
            except (AttributeError, gp.GurobiError):
                gap = None
        m.dispose()
        self.elastic_status.append(status)
        self.elastic_times.append(time.perf_counter() - start)
        return d, status, obj, gap

    def elastic_columns(self) -> dict:
        """Colonne dei risultati del repair elastico (ELASTIC_COLUMNS), nello stesso ordine."""
        values = (len(self.elastic_times), list(self.elastic_times), list(self.elastic_status), list(self.elastic_objs),
                  list(self.elastic_gaps), list(self.elastic_n_violated), list(self.elastic_sum_d),
                  list(self.elastic_released), list(self.elastic_uncovered))
        return dict(zip(ELASTIC_COLUMNS, values))

    def _log_elastic_round(self, obj, gap, d: dict, released: float, uncovered: int):
        self.elastic_objs.append(obj)
        self.elastic_gaps.append(gap)
        self.elastic_n_violated.append(len(d))
        self.elastic_sum_d.append(sum(d.values()))
        self.elastic_released.append(released)
        self.elastic_uncovered.append(uncovered)

    def _build_elastic_model(self, m) -> Callable:
        """
        Variabili, vincoli e obiettivo (min Σ τ_r) del modello elastico nel modello m, in blocco. Ritorna una funzione da
        chiamare a modello risolto: dà le coppie (risorsa r, carico riassegnato − ρ_r), almeno per le risorse in cui è > 0.
        """
        raise NotImplementedError

    def _deactivate_unused(self):
        """Disattiva le risorse attive senza carico dopo un repair senza obiettivo (I11); niente senza costi di attivazione."""
        pass

    def _after_elastic_release(self):
        """Operazioni dopo i rilasci di un giro elastico (CFL: chiusura delle facility rimaste vuote)."""
        pass

    @abstractmethod
    def _handle_infeasibility(self):
        raise NotImplementedError

    @abstractmethod
    def _assign_solutions(self):
        raise NotImplementedError