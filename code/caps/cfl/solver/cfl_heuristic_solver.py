import math
from collections import Counter, defaultdict

import networkx as nx
import gurobipy as gp
import numpy as np
from gurobipy import GRB

from caps.cfl.elements.client import Client
from caps.cfl.elements.facility import Facility
from caps.cfl.solver.cfl_critical_resources import CFL_Critical_Resources
from caps.cfl.solver.cfl_models import Assignment_Model
from caps.general.general_solver import FIXED_WINDOW_MODES, General_Solver
from caps.general.improvement import EPS_DEMAND, Improvement_Entity, fixed_moves
from caps.general.neighbourhood import NB_Entity
from caps.cfl.solver.cfl_windows import CFL_Windows


BIG_M = 10**6

def total_solution_cost(clients, facilities, is_TB_instance: bool = True) -> int:
    open_cost = sum(fac.activation_cost for fac in facilities if fac.is_open)

    ship_cost = 0
    for cl in clients:
        for fid, q in cl.shipment_by_facility.items():
            d = cl.distances_to_facilities.get(fid, BIG_M)
            if d == math.inf:
                d = BIG_M
            ship_cost += d * q if is_TB_instance else d

    return open_cost + ship_cost



class CFL_Heuristic_Solver(General_Solver):
    def __init__(
        self,
        G: nx.Graph,
        clients: list[Client],
        facilities: list[Facility],
        critical_resources: CFL_Critical_Resources | None = None,
        time_limit: int | None = 1800,
        verbose: bool | None = False,
        scope: set | None = None,
        initial_release: bool = True,
        repair_mode: str = "global",
        improve: bool = False,
        cluster_of: dict | None = None,
        repair_objective: bool = True,
        repair_budget: float | None = None,
        improve_mode: str = "zone",
        nb_max_size: float | None = None,
        nb_target_time: float | None = None
    ):
        # repair_objective: metodo finale (I11 di workflow/specs/repair-improvement.md), vedi General_Solver.
        # repair_budget, improve_mode, nb_max_size, nb_target_time: workflow/specs/improvement-neighbourhoods.md, vedi
        # General_Solver
        super().__init__(time_limit, verbose, repair_mode, improve, repair_objective, repair_budget, improve_mode,
                         nb_max_size, nb_target_time)
        # passo di miglioramento (workflow/specs/repair-improvement.md): serve la parte fissa di tutti i clienti, quindi
        # risorse critiche e repair su tutti i clienti (non per componenti); cluster_of = {id cliente: indice del
        # cluster}, per le facility condivise R^sh (I3)
        if improve and (critical_resources is None or scope is not None):
            raise ValueError("il passo di miglioramento richiede le risorse critiche e il repair su tutti i clienti")
        self.cluster_of = cluster_of
        self._fixed_shipments = None   # parte fissa al momento dell'ultimo repair model (solo con improve)
        self._improve_vars = None
        # repair per componenti (caps/general/component_repair.py): scope = id dei clienti della componente, il modello
        # contiene solo quelli; initial_release = False perché il rilascio lo gestisce il repair per componenti
        self.scope = scope
        self.G = G
        self.clients = clients
        self.facilities = facilities
        self.fac_by_id = {f.id: f for f in facilities}
        self._client_by_id = {c.id: c for c in clients}
        self.fixed_cost_before = 0


        self.critical_resources = critical_resources
        if improve and improve_mode in FIXED_WINDOW_MODES:
            self._cluster_costs = self._entity_costs()      # prima di ogni rilascio: soluzione dei cluster (F4)
        if critical_resources:
            if initial_release and not critical_resources.is_initially_feasible:
                self.critical_resources.release_units()
                self._close_empty_facilities()
            self.fixed_cost_before = total_solution_cost(self.clients, self.facilities)


        self._model: Assignment_Model | None = None     # ultimo modello costruito (completo, cluster o riparazione)
        self.open_ids: set[int] = set()     # facility aperte nella soluzione del modello, salvate da release_model

    def release_model(self) -> None:
        if self.m is not None and self.m.SolCount > 0:
            self.open_ids = set(self.open_facilities())
        super().release_model()
        self._model = None

    def open_facilities(self) -> list[int]:
        """Id crescenti delle facility aperte nella soluzione di self.m (che deve averne una)."""
        return self._model.open_facilities()


    # ------------------------------------------------------------------ modelli (caps/cfl/solver/cfl_models.py)

    def _build_model(self) -> None:
        """Modello completo e dei cluster (senza risorse critiche, capacità piene) o modello di riparazione."""
        repair = bool(self.critical_resources)
        if repair:
            if self.improve:
                # parte fissa prima che il repair aggiunga la domanda rilasciata: ogni repair model parte dalla parte fissa
                # del momento, quindi alla fine resta quella dell'ultimo, il cui risultato viene assegnato
                self._fixed_shipments = {c.id: dict(c.shipment_by_facility) for c in self.clients}
            clients, demand = self._released_clients()
            capacity = self.critical_resources.left_caps
        else:
            clients, demand = self.clients, [c.demand for c in self.clients]
            capacity = {f.id: f.capacity for f in self.facilities}
        model = self._model = Assignment_Model(clients, demand, capacity, self.SINGLE_SOURCE, only_usable=repair)

        # nel repair le facility già aperte non si pagano; costi per unità di domanda per tutte le istanze (letteratura:
        # convertiti alla lettura, L3 di workflow/specs/literature-instances.md)
        facilities = [self.fac_by_id[fid] for fid in model.fids]
        opening = [0 if repair and f.is_open else f.activation_cost for f in facilities]
        unit_costs = np.array([self._unit_cost(c, fid) for fid, c in model.pairs], dtype=float)
        shipping = unit_costs * model.demand_of_y if self.SINGLE_SOURCE else unit_costs
        model.add_variables(self.m, np.concatenate([np.array(opening, dtype=float), shipping]))
        if repair:
            model.add_open(self.m, self._is_open)
        model.add_assignment(self.m)
        model.add_capacity(self.m, np.array([capacity[fid] for fid in model.rows], dtype=float))
        model.add_links(self.m)

    def _build_elastic_model(self, m):
        """
        Modello elastico del CFL (workflow/specs/repair-elastic.md, E8): come il repair model, ma una facility resta candidata
        se basta la sua capacità piena (non la residua), e i vincoli forti usano la capacità piena, fino alla quale può salire
        la capacità effettiva con τ. Capacità: carico riassegnato ≤ ρ_f x_f + τ_f, con τ_f ≤ λ_f^fix = capacità − capacità
        residua; le facility chiuse nella parte fissa (R^0) hanno λ^fix = 0, quindi niente τ e si possono usare solo aprendole.
        """
        clients, demand = self._released_clients()
        full = {f.id: f.capacity for f in self.facilities}
        model = Assignment_Model(clients, demand, full, self.SINGLE_SOURCE, only_usable=True)
        rho = np.array([self.critical_resources.left_caps[fid] for fid in model.rows], dtype=float)
        fixed_load = np.array([full[fid] for fid in model.rows], dtype=float) - rho
        with_tau = np.flatnonzero(fixed_load > 1e-9)

        model.add_variables(m, np.repeat([0.0, 1.0], [model.n_x + model.n_y, len(with_tau)]), tau_ub=fixed_load[with_tau])
        model.add_open(m, self._is_open)
        model.add_assignment(m)
        model.add_links(m)
        model.add_capacity(m, rho, with_tau)
        return lambda: zip(model.rows, (model.loads() - rho).tolist())

    def _is_open(self, fid: int) -> bool:
        return self.fac_by_id[fid].is_open

    def _released_clients(self) -> tuple[list[Client], list]:
        """Clienti con domanda rilasciata (solo quelli della componente, se c'è) e quanta."""
        removed = self.critical_resources.removed_units_by_client
        clients = [c for c in self.clients if removed.get(c.id, 0) > 0 and (self.scope is None or c.id in self.scope)]
        return clients, [removed[c.id] for c in clients]

    def _assign_solutions(self):
        if self.m.SolCount <= 0:
            return
        model = self._model
        # nel repair le spedizioni si aggiungono a quelle della parte fissa e nessuna facility si chiude
        additive = bool(self.critical_resources)
        opened = set(model.open_facilities())
        for fid in model.fids:
            if fid in opened:
                self.fac_by_id[fid].is_open = True
            elif not additive:
                self.fac_by_id[fid].is_open = False

        for (fid, c), y, demand in zip(model.pairs, model.y_values().tolist(), model.demand_of_y.tolist()):
            if self.SINGLE_SOURCE:
                if y <= 0.5:
                    continue
                q = int(demand)
            else:
                if y <= 1e-6:   # zeri numerici del solver: non sono spedizioni
                    continue
                q = y
            f = self.fac_by_id[fid]
            if additive:
                f.shipment_by_client[c.id] = f.shipment_by_client.get(c.id, 0) + q
                c.shipment_by_facility[fid] = c.shipment_by_facility.get(fid, 0) + q
            else:
                f.shipment_by_client[c.id] = q
                c.shipment_by_facility[fid] = q


    def _close_empty_facilities(self):
        # dopo un rilascio, una facility aperta senza più clienti nella parte fissa viene spenta: se la repair la riusa ne
        # paga di nuovo l'apertura (risorse R^0 del paper), altrimenti resta chiusa e il suo costo non viene pagato
        for f in self.facilities:
            if f.is_open and sum(f.shipment_by_client.values()) <= 1e-6:
                f.is_open = False

    def _deactivate_unused(self):
        # repair senza obiettivo (I11): le facility aperte dal repair e rimaste senza spedizioni si chiudono
        self._close_empty_facilities()

    def _handle_infeasibility(self):
        if self.critical_resources and self.repair_mode == "elastic":   # workflow/specs/repair-elastic.md
            return self._handle_infeasibility_elastic()
        if self.critical_resources:
            # il progresso si misura sulla quantità rilasciata: nel caso a domanda divisibile si rilasciano unità anche da clienti già rilasciati
            before = sum(self.critical_resources.removed_units_by_client.values())
            if not self.critical_resources.increment_tol():   # niente più da rilasciare: la repair si ferma (prima ciclava all'infinito)
                return False
            self.critical_resources.release_units()
            self._close_empty_facilities()
            self.fixed_cost_before = total_solution_cost(self.clients, self.facilities)
            return sum(self.critical_resources.removed_units_by_client.values()) > before

        else:
            # ogni cliente del modello infeasible riceve la facility successiva in ordine di distanza (come T + 1 in MCPA);
            # le facility nuove entrano anche nel modello: per un cluster self.facilities è la lista cluster.facilities
            changed = False
            for client in self.clients:
                if len(client.k_facilities) < len(client.all_facilities):
                    client.add_facility()
                    changed = True
                    new_facility = client.k_facilities[-1]
                    if new_facility.id not in self.fac_by_id:
                        self.facilities.append(new_facility)
                        self.fac_by_id[new_facility.id] = new_facility
            return changed


    # ------------------------------------------------------------------ repair elastico

    def _after_elastic_release(self):
        # come dopo i rilasci del repair attuale: facility rimaste vuote chiuse, costo della parte fissa aggiornato
        self._close_empty_facilities()
        self.fixed_cost_before = total_solution_cost(self.clients, self.facilities)

    # ------------------------------------------------------------------ passo di miglioramento

    # True nel single source: ogni cliente servito per intero da una sola facility (variabili binarie nel modello finale)
    SINGLE_SOURCE = False

    @staticmethod
    def _unit_cost(client: Client, fid: int) -> float:
        # costo per unità di domanda, come nei modelli
        d = client.distances_to_facilities.get(fid, BIG_M)
        return BIG_M if d == math.inf else d

    def _improvement_entities(self) -> list:
        """
        Clienti come entità del passo: opzioni = facility candidate (k_facilities) con costo per unità di domanda, domanda
        fissa = spedizioni della parte fissa, domanda rilasciata = removed_units_by_client. Senza repair (I4) la parte
        fissa è la soluzione attuale.
        """
        released = self.critical_resources.removed_units_by_client
        entities = []
        for c in self.clients:
            options = {f.id: self._unit_cost(c, f.id) for f in c.k_facilities}
            missing = set(c.shipment_by_facility) - set(options)
            if missing:
                raise ValueError(f"passo di miglioramento: il cliente {c.id} spedisce da facility fuori dalle candidate "
                                 f"{sorted(missing)}")
            mu = released.get(c.id, 0)
            if self._fixed_shipments is None:
                if mu > EPS_DEMAND:
                    raise ValueError("passo di miglioramento: domanda rilasciata senza la parte fissa del repair")
                source = c.shipment_by_facility
            else:
                source = self._fixed_shipments.get(c.id, {})
            fixed = {fid: q for fid, q in source.items() if q > EPS_DEMAND}
            cluster = self.cluster_of.get(c.id) if self.cluster_of is not None else None
            entities.append(Improvement_Entity(c.id, options, fixed, mu, cluster))
        return entities

    def _option_resources(self, entity, option) -> set:
        return {option}

    def _activation_cost_function(self):
        return lambda fid: self.fac_by_id[fid].activation_cost

    def _current_cost(self) -> float:
        return total_solution_cost(self.clients, self.facilities)

    def _set_improvement_model(self, m, entities, zone) -> float:
        """
        Modello finale (eq. zone:obj-zone:dom) sui clienti della zona. Parte ferma: tutte le spedizioni dei clienti fuori
        dalla zona e la domanda bloccata di quelli dentro; le facility con carico fermo restano aperte (z = 1, apertura
        già pagata), le altre si aprono o si chiudono pagando l'apertura. Single source: y binaria per cliente e
        facility, quantità = domanda da assegnare; multi source: quantità continua con i vincoli forti. Soluzione di
        partenza: quella attuale (I1). Ritorna il costo della parte ferma.
        """
        by_key = {e.key: e for e in entities}
        in_zone = set(zone.entities)

        frozen = defaultdict(float)     # carico della parte ferma λ^F
        clients = self.clients
        if zone.window and self._imp_outside is not None:
            # passo a finestre: il carico dei clienti fuori dalla zona è fisso per tutto il passo e si calcola una volta
            # (_improvement_snapshot); qui si scorrono solo i clienti della zona (revisione del code-reviewer del
            # 12/12/2026)
            outside, clients = self._imp_outside
            frozen.update(outside)
        for c in clients:
            if c.id in in_zone:
                if c.id in zone.blocked:
                    o, q = zone.blocked[c.id]
                    frozen[o] += q
            else:
                # passo a finestre: i clienti della zona fuori dalla finestra restano fermi, anche se rilasciati
                if by_key[c.id].released > EPS_DEMAND and not zone.window:
                    raise ValueError(f"passo di miglioramento: cliente rilasciato {c.id} fuori dalla zona")
                for fid, q in c.shipment_by_facility.items():
                    frozen[fid] += q

        def rho(fid):                   # capacità libera ρ^F
            return self.fac_by_id[fid].capacity - frozen.get(fid, 0.0)

        variables = {}      # id cliente -> [(fid, variabile, quantità per unità della variabile)]
        current = {}        # id cliente -> {fid: quantità} della soluzione attuale, senza la domanda bloccata
        amount = {}         # id cliente -> domanda da assegnare b_e - x̄^B_e
        for cid in zone.entities:
            c = self._client_by_id[cid]
            now = dict(c.shipment_by_facility)
            blocked = zone.blocked.get(cid)
            if blocked is not None:
                now[blocked[0]] -= blocked[1]
            now = {fid: q for fid, q in now.items() if q > EPS_DEMAND}
            q_e = c.demand - (blocked[1] if blocked is not None else 0)
            # passo a finestre: le spedizioni vengono da finestre precedenti (quantità continue di Gurobi nel MS), quindi
            # la tolleranza è quella dei controlli numerici del passo (check_tol di fixed_moves)
            tol = 1e-4 if zone.window else 1e-6
            if abs(sum(now.values()) - q_e) > tol * max(1.0, q_e):
                raise ValueError(f"passo di miglioramento: il cliente {cid} non ha tutta la domanda assegnata")
            current[cid], amount[cid] = now, q_e
            vs = []
            for fid in zone.usable[cid]:
                if fid not in now:
                    left = rho(fid)
                    if (left < q_e - EPS_DEMAND) if self.SINGLE_SOURCE else (left <= EPS_DEMAND):
                        continue    # non c'è posto: l'opzione non si può usare
                if self.SINGLE_SOURCE:
                    var = m.addVar(vtype=GRB.BINARY)
                    var.Start = 1 if fid in now else 0
                    vs.append((fid, var, q_e))
                else:
                    var = m.addVar(lb=0, ub=q_e, vtype=GRB.CONTINUOUS)
                    var.Start = now.get(fid, 0.0)
                    vs.append((fid, var, 1.0))
            if set(now) - {fid for fid, _, _ in vs}:
                raise ValueError(f"passo di miglioramento: la soluzione attuale del cliente {cid} non è tra le opzioni "
                                 f"del modello")
            variables[cid] = vs

        fids = sorted({fid for vs in variables.values() for fid, _, _ in vs})
        z = {}
        for fid in fids:
            z[fid] = m.addVar(vtype=GRB.BINARY, lb=1 if frozen.get(fid, 0.0) > EPS_DEMAND else 0)
            z[fid].Start = 1 if self.fac_by_id[fid].is_open else 0
        paid = [fid for fid in fids if frozen.get(fid, 0.0) <= EPS_DEMAND]   # facility con l'apertura nell'obiettivo

        load = defaultdict(list)
        ship = []
        for cid in zone.entities:
            e, vs = by_key[cid], variables[cid]
            if self.SINGLE_SOURCE:
                m.addConstr(gp.quicksum(var for _, var, _ in vs) == 1)
            else:
                m.addConstr(gp.quicksum(var for _, var, _ in vs) == amount[cid])
            for c_th, cum in zone.thresholds.get(cid, []):      # la domanda fissa non paga di più
                m.addConstr(gp.quicksum(k * var for fid, var, k in vs if e.options[fid] <= c_th) >= cum)
            for fid, var, k in vs:
                load[fid].append(k * var)
                ship.append(e.options[fid] * k * var)
                if self.SINGLE_SOURCE:
                    m.addConstr(var <= z[fid])
                else:
                    m.addConstr(var <= min(amount[cid], max(rho(fid), 0.0)) * z[fid])
        for fid in fids:
            m.addConstr(gp.quicksum(load[fid]) <= rho(fid) * z[fid])
        m.setObjective(gp.quicksum(self.fac_by_id[fid].activation_cost * z[fid] for fid in paid) + gp.quicksum(ship),
                       GRB.MINIMIZE)

        self._improve_vars = (variables, z)
        start_obj = (sum(self.fac_by_id[fid].activation_cost for fid in paid if self.fac_by_id[fid].is_open)
                     + sum(by_key[cid].options[fid] * q for cid, now in current.items() for fid, q in now.items()))
        return self._current_cost() - start_obj

    def _assign_improvement(self, m, entities, zone) -> dict:
        """
        Spedizioni dei clienti della zona = domanda bloccata + soluzione del modello; facility del modello aperte o chiuse
        come dice z, ma una facility con spedizioni resta aperta (MS: z appena sopra zero, entro la tolleranza di Gurobi,
        può lasciare spedizioni minime; il costo si calcola poi sullo stato vero). Unità mosse e scese in quantità di
        domanda (fixed_moves, come I8 nel CPA). Prima si calcolano tutti i cambi, poi si applicano: un errore nei
        controlli lascia intatta la soluzione di partenza.
        """
        variables, z = self._improve_vars       # finestre fisse: solo i clienti che cambiano (_window_state)
        by_key = self._win_entities or {e.key: e for e in entities}
        moved = down = 0.0
        new_by_client = {}
        for cid in variables:
            e = by_key[cid]
            new = {}
            for fid, var, k in variables[cid]:
                q = (k if var.X > 0.5 else 0) if self.SINGLE_SOURCE else var.X
                if q > EPS_DEMAND:
                    new[fid] = q
            blocked = zone.blocked.get(cid)
            free_fixed = {o: q for o, q in e.fixed.items() if blocked is None or o != blocked[0]}
            mv, dn = fixed_moves(free_fixed, new, e.options)
            moved += mv
            down += dn
            if blocked is not None:
                new[blocked[0]] = new.get(blocked[0], 0) + blocked[1]
            new_by_client[cid] = new

        for cid, new in new_by_client.items():
            c = self._client_by_id[cid]
            for fid in c.shipment_by_facility:
                self.fac_by_id[fid].shipment_by_client.pop(cid, None)
            c.shipment_by_facility.clear()
            c.shipment_by_facility.update(new)
            for fid, q in new.items():
                self.fac_by_id[fid].shipment_by_client[cid] = q

        closed = opened = 0
        for fid, var in z.items():
            f = self.fac_by_id[fid]
            now_open = var.X > 0.5 or sum(f.shipment_by_client.values()) > EPS_DEMAND
            if f.is_open and not now_open:
                closed += 1
            elif not f.is_open and now_open:
                opened += 1
            f.is_open = now_open
        return {"improve_units_moved": moved, "improve_units_down": down,
                "improve_activations_closed": closed, "improve_activations_opened": opened}


    # ------------------------------------------------------------------ passo a finestre
    # workflow/specs/improvement-neighbourhoods.md, revisione del 12/12/2026. Peso = 1 per cliente (default, come il
    # limite M dei cluster); il modello su una finestra è _set_improvement_model con la zona ristretta; la regola della
    # domanda fissa si controlla già rispetto alla soluzione del repair (fixed_moves su e.fixed, W6).

    _imp_outside = None     # (carico per facility, clienti della zona) della parte fuori dalla zona, fissata all'inizio

    _windows: CFL_Windows | None = None     # finestre fisse (caps/cfl/solver/cfl_windows.py)
    _win_entities = None                    # finestre fisse: id -> entità del passo

    def _prepare_windows(self, entities, zone) -> None:
        self._windows = CFL_Windows(self.clients, self.facilities, entities, zone, self.SINGLE_SOURCE)
        self._win_entities = {e.key: e for e in entities}

    def _start_window_load(self) -> None:
        self._windows.start_load()

    def _set_window_model(self, m, zone, current_cost) -> float:
        return current_cost - self._windows.build_model(m, zone.entities)

    def _update_window_load(self, state) -> None:
        self._windows.update(state[0])

    def _window_cost_change(self, state) -> float:
        shipments, is_open = state
        change = 0
        for cid, old in shipments.items():
            c = self._client_by_id[cid]
            if c.shipment_by_facility != old:
                change += (sum(self._unit_cost(c, fid) * q for fid, q in c.shipment_by_facility.items())
                           - sum(self._unit_cost(c, fid) * q for fid, q in old.items()))
        for fid, was_open in is_open.items():
            f = self.fac_by_id[fid]
            if f.is_open != was_open:
                change += f.activation_cost if f.is_open else -f.activation_cost
        return change

    def _entity_costs(self) -> dict:
        # costo di spedizione di ogni cliente, senza aperture
        return {c.id: sum(self._unit_cost(c, fid) * q for fid, q in c.shipment_by_facility.items()) for c in self.clients}

    def _improvement_snapshot(self, entities, zone):
        # carico dei clienti fuori dalla zona (fermi per tutto il passo) e clienti della zona, nell'ordine di self.clients
        by_key = {e.key: e for e in entities}
        in_zone = set(zone.entities)
        outside = defaultdict(float)
        zone_clients = []
        for c in self.clients:
            if c.id in in_zone:
                zone_clients.append(c)
                continue
            if by_key[c.id].released > EPS_DEMAND:
                raise ValueError(f"passo di miglioramento: cliente rilasciato {c.id} fuori dalla zona")
            for fid, q in c.shipment_by_facility.items():
                outside[fid] += q
        self._imp_outside = (dict(outside), zone_clients)
        return {f.id: f.is_open for f in self.facilities}

    def _window_state(self, entities, zone):
        # spedizioni dei clienti e stato delle facility, per tornare indietro (N9.3); finestre fisse: solo i clienti che
        # cambiano nella soluzione del modello e le facility del modello
        if self._windows is None:
            clients, facilities = zone.entities, self.facilities
        else:
            self._improve_vars = self._windows.solution()
            clients, facilities = self._improve_vars[0], self._windows.facilities_in_model()
        return ({cid: dict(self._client_by_id[cid].shipment_by_facility) for cid in clients},
                {f.id: f.is_open for f in facilities})

    def _window_restore(self, state) -> None:
        shipments, is_open = state
        for cid, old in shipments.items():
            c = self._client_by_id[cid]
            for fid in c.shipment_by_facility:
                self.fac_by_id[fid].shipment_by_client.pop(cid, None)
            c.shipment_by_facility.clear()
            c.shipment_by_facility.update(old)
            for fid, q in old.items():
                self.fac_by_id[fid].shipment_by_client[cid] = q
        for fid, was_open in is_open.items():
            self.fac_by_id[fid].is_open = was_open

    def _improvement_moves(self, entities, zone, snapshot) -> dict:
        # domanda fissa spostata e scesa rispetto alla soluzione del repair (fixed_moves, come _assign_improvement) e
        # facility chiuse e aperte rispetto all'inizio del passo
        by_key = {e.key: e for e in entities}
        moved = down = 0.0
        for cid in zone.entities:
            e = by_key[cid]
            new = {fid: q for fid, q in self._client_by_id[cid].shipment_by_facility.items() if q > EPS_DEMAND}
            blocked = zone.blocked.get(cid)
            if blocked is not None:
                new[blocked[0]] -= blocked[1]
                new = {fid: q for fid, q in new.items() if q > EPS_DEMAND}
            free_fixed = {o: q for o, q in e.fixed.items() if blocked is None or o != blocked[0]}
            mv, dn = fixed_moves(free_fixed, new, e.options)
            moved += mv
            down += dn
        closed = sum(1 for f in self.facilities if snapshot[f.id] and not f.is_open)
        opened = sum(1 for f in self.facilities if not snapshot[f.id] and f.is_open)
        return {"improve_units_moved": moved, "improve_units_down": down,
                "improve_activations_closed": closed, "improve_activations_opened": opened}

    # ------------------------------------------------------------------ passo a vicinati
    # workflow/specs/improvement-neighbourhoods.md. Entità = cliente, opzione = facility candidata, unità = unità di
    # domanda, costo per unità = distanza (come _unit_cost), risorsa = facility con capacità e costo di apertura (N7),
    # peso = 1 per cliente (come il limite M dei cluster, N3.5). Single source: si sposta tutta la domanda (step =
    # domanda); multi source: quantità continua. Il modello sul vicinato è quello della parte comune.

    def _nb_entities(self) -> list:
        entities = []
        for c in sorted(self.clients, key=lambda c: c.id):
            options = {f.id: self._unit_cost(c, f.id) for f in c.k_facilities}
            current = Counter({fid: q for fid, q in c.shipment_by_facility.items() if q > EPS_DEMAND})
            missing = set(current) - set(options)
            if missing:
                raise ValueError(f"passo a vicinati: il cliente {c.id} spedisce da facility fuori dalle candidate "
                                 f"{sorted(missing)}")
            if abs(sum(current.values()) - c.demand) > 1e-6 * max(1.0, c.demand):
                raise ValueError(f"passo a vicinati: il cliente {c.id} non ha tutta la domanda assegnata")
            if self.SINGLE_SOURCE:
                entities.append(NB_Entity(key=c.id, options=options, current=current, weight=1, step=c.demand))
            else:
                entities.append(NB_Entity(key=c.id, options=options, current=current, weight=1, step=1, divisible=True,
                                          total=c.demand))
        return entities

    def _nb_capacity(self, resource) -> float:
        return self.fac_by_id[resource].capacity

    def _nb_is_active(self, resource) -> bool:
        return self.fac_by_id[resource].is_open

    def _nb_apply(self, assignment: dict, activations: dict) -> Counter:
        """
        Spedizioni dei clienti del vicinato = assegnazione del modello; facility aperte o chiuse come dice il modello
        (una facility con spedizioni resta aperta). Unità mosse = domanda che lascia una facility; scese = parte che va
        su una facility più vicina (abbinando le uscite più care con gli arrivi meno cari).
        """
        changes = Counter()
        for cid, new in assignment.items():
            c = self._client_by_id[cid]
            old = dict(c.shipment_by_facility)
            out = sorted(((self._unit_cost(c, fid), q - new.get(fid, 0)) for fid, q in old.items()
                          if q - new.get(fid, 0) > EPS_DEMAND), key=lambda t: -t[0])
            inn = sorted(([self._unit_cost(c, fid), q - old.get(fid, 0)] for fid, q in new.items()
                          if q - old.get(fid, 0) > EPS_DEMAND), key=lambda t: t[0])
            i = 0
            for cost, q in out:
                changes["moved"] += q
                while q > EPS_DEMAND and i < len(inn):
                    take = min(q, inn[i][1])
                    if inn[i][0] < cost:
                        changes["down"] += take
                    q -= take
                    inn[i][1] -= take
                    if inn[i][1] <= EPS_DEMAND:
                        i += 1
            for fid in old:
                self.fac_by_id[fid].shipment_by_client.pop(cid, None)
            c.shipment_by_facility.clear()
            for fid, q in new.items():
                c.shipment_by_facility[fid] = q
                self.fac_by_id[fid].shipment_by_client[cid] = q
        for fid, on in activations.items():
            f = self.fac_by_id[fid]
            on = on or sum(f.shipment_by_client.values()) > EPS_DEMAND
            if f.is_open and not on:
                changes["closed"] += 1
            elif not f.is_open and on:
                changes["opened"] += 1
            f.is_open = on
        return changes
