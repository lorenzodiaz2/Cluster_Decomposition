import math
import time
from functools import partial
import gurobipy as gp
from gurobipy import GRB, Model
from abc import ABC, abstractmethod

from caps.general.improvement import IMPROVE_COLUMNS, compute_zone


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
        repair_objective: bool = True
    ):
        self.m = None
        self.status = None
        self.time_limit = time_limit
        self.model_times = []
        self.resolution_times = []
        self.first_solution_times = []     # per ogni modello risolto: secondi alla prima soluzione (None se nessuna)
        self.output_flag = 1 if verbose else 0
        self.gap = None
        self.incumbent = Incumbent()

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


    def solve(self):
        self._set_model()
        self._optimize_model()
        while self.status == "INFEASIBLE":
            changed = self._handle_infeasibility()
            if not changed:
                break
            self._set_model()
            self._optimize_model()
        self._assign_solutions()
        if not self.repair_objective and self.status == "OPTIMAL":
            # I11: senza obiettivo il repair può attivare risorse che restano senza carico (nel CFL aprire una facility non
            # costa nulla): si disattivano, senza perdere l'ammissibilità e senza aumentare il costo (revisione del
            # code-reviewer del 05/12/2026)
            self._deactivate_unused()
        if self.improve and self.status == "OPTIMAL":
            self.run_improvement()


    # ------------------------------------------------------------------ passo di miglioramento

    def run_improvement(self):
        """
        Passo di miglioramento (Capitolo 3 di workflow/specs/repair-elastic-esempio.tex) sulla soluzione attuale, che deve
        essere ammissibile: domanda bloccata e zona (parte comune), poi il modello finale del problema sulle entità della
        zona, con la soluzione attuale come prima soluzione (I1) e gli stessi parametri del repair model (I5). Se la zona
        è vuota non si costruisce nessun modello. Si può chiamare anche senza repair (soluzione unita ammissibile, I4).
        """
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

        self._set_variables()
        self._set_constraints()
        self._set_objective()
        if not self.repair_objective:
            # I11: obiettivo nullo. _set_objective resta chiamato perché nel CFL prepara anche i costi delle coppie
            self.m.setObjective(gp.LinExpr(), GRB.MINIMIZE)

        self.model_times.append(time.perf_counter() - start)


    def _optimize_model(self):
        start = time.perf_counter()
        self.m.Params.TimeLimit = self.time_limit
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
        m.Params.TimeLimit = self.time_limit
        loads, taus = self._set_elastic_model(m)
        m.setObjective(gp.quicksum(taus), GRB.MINIMIZE)
        m.optimize()

        status_map = {GRB.OPTIMAL: "OPTIMAL", GRB.TIME_LIMIT: "TIME_LIMIT", GRB.INFEASIBLE: "INFEASIBLE",
                      GRB.INTERRUPTED: "INTERRUPTED", GRB.SUBOPTIMAL: "SUBOPTIMAL"}
        status = status_map.get(m.Status, str(m.Status))
        d, obj, gap = None, None, None
        if m.SolCount > 0:
            d = {}
            for r, (load, rho) in loads.items():
                excess = load.getValue() - rho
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

    def _set_elastic_model(self, m):
        """
        Variabili e vincoli del modello elastico nel modello m. Ritorna (loads, taus): loads = {risorsa: (espressione del
        carico riassegnato, ρ_r)} per ogni vincolo di capacità, taus = lista delle variabili τ_r.
        """
        raise NotImplementedError

    def _deactivate_unused(self):
        """Disattiva le risorse attive senza carico dopo un repair senza obiettivo (I11); niente senza costi di attivazione."""
        pass

    def _after_elastic_release(self):
        """Operazioni dopo i rilasci di un giro elastico (CFL: chiusura delle facility rimaste vuote)."""
        pass

    @abstractmethod
    def _set_variables(self):
        raise NotImplementedError

    @abstractmethod
    def _set_constraints(self):
        raise NotImplementedError

    @abstractmethod
    def _set_objective(self):
        raise NotImplementedError

    @abstractmethod
    def _handle_infeasibility(self):
        raise NotImplementedError

    @abstractmethod
    def _assign_solutions(self):
        raise NotImplementedError