from collections import defaultdict
import networkx as nx
import heapq

from caps.mcpa.elements.agent import Agent
from caps.general.general_critical_resources import General_Critical_Resources
from caps.mcpa.elements.pair import OD_Pair


class MCPA_Critical_Resources(General_Critical_Resources):
    def __init__(
        self,
        G: nx.Graph,
        od_pairs: list[OD_Pair]
    ):
        self.G = G
        super().__init__(od_pairs)

        self.critical_od_pairs = set()
        self.violated_od_pairs = set()


    def _compute_residuals(self):
        self.capacities = {v: self.G.nodes[v]["capacity"] for v in self.G.nodes}
        self.agents_per_resource = defaultdict(set)
        self.agents = [a for od in self.elements for a in od.agents]
        for a in self.agents:
            for t, v in enumerate(a.path.visits):
                self.agents_per_resource[(v, t)].add(a)

        return {(v, t): (self.capacities[v] - len(agents)) for (v, t), agents in self.agents_per_resource.items()}


    def _compute_relevant_resources(self):
        self.od_by_agent = {}
        self.paths_by_od = {}
        self.resources_by_path = {}

        for od in self.elements:
            all_paths_visits = [tuple(p.visits) for p in od.all_paths]
            self.paths_by_od[od] = all_paths_visits
            for path_visits in all_paths_visits:
                self.resources_by_path[path_visits] = [(path_visits[t], t) for t in range(len(path_visits))]

            for a in od.agents:
                self.od_by_agent[a] = od

        self.violated_od_pairs = {
            self.od_by_agent[a]
            for vr in self.violated_resources
            for a in self.agents_per_resource.get(vr, ())
        }
        # coppie OD coinvolte: quelle in violazione e quelle con agenti già rilasciati (le risorse rilevanti si allargano)
        involved = self.violated_od_pairs | {self.od_by_agent[a] for a in self.released_units}
        if not involved:
            return None

        rel = {
            r
            for od in involved
            for path_visits in self.paths_by_od[od]
            for r in self.resources_by_path[path_visits]
        }
        return rel


    def _compute_score(self, candidate: Agent):
        """
        Ritorna una tupla confrontata in ordine lessicografico (vince la più grande):
          1. score: max sulle alternative del residuo minimo lungo l'alternativa (+1 sui nodi condivisi con il path attuale)
          2. numero di risorse critiche sul path attuale: rilasciarlo alleggerisce più violazioni insieme
          3. -(aumento di ritardo) verso l'alternativa che determina lo score (a parità di residuo minimo, la più corta)
          4. -id dell'agente: spareggio finale deterministico
        """
        a_visits = tuple(candidate.path.visits)
        own = {(v, t) for t, v in enumerate(a_visits)}  # risorse che il candidato libererebbe
        alternatives = (visited_nodes for visited_nodes in self.paths_by_od[self.od_by_agent[candidate]] if visited_nodes != a_visits)

        score = float("-inf")
        best_len = None
        for alternative in alternatives:
            alt_len = len(alternative)
            _min = float("inf")
            for (v, t) in self.resources_by_path[alternative]:
                occ = len(self.agents_per_resource.get((v, t), ()))
                res = self.residuals.get((v, t), self.capacities[v] - occ)
                if (v, t) in own:
                    res += 1
                if res < _min:
                    _min = res
                    if _min < score or (_min == score and alt_len >= best_len):
                        break
            if _min > score or (_min == score and alt_len < best_len):
                score = _min
                best_len = alt_len

        n_critical = len(own & self.critical_resources)
        delay_increase = best_len - len(a_visits) if best_len is not None else float("inf")
        return score, n_critical, -delay_increase, -candidate.id


    def _get_candidates(self, resource):
        return self.agents_per_resource.get(resource, ())

    def _recompute(self, agent: Agent):
        for t, v in enumerate(agent.path.visits):
            key = (v, t)
            self.agents_per_resource[key].discard(agent)
            if len(self.agents_per_resource[key]) == 0:
                self.agents_per_resource.pop(key)

            new_residual = self.residuals[key] + 1
            self.residuals[key] = new_residual

            if self.relevant_resources is not None and key not in self.relevant_resources:
                self.critical_resources.discard(key)
            else:
                if new_residual < self.current_tol:
                    heapq.heappush(self._heap, (new_residual, key))
                else:
                    self.critical_resources.discard(key)

            if new_residual == self.capacities[v]:
                self.residuals.pop(key, None)

        self.released_units.add(agent)


    def _update_residuals(self):
        self.residuals = {(v, t): (self.capacities[v] - len(agents)) for (v, t), agents in self.agents_per_resource.items()}

    # ----- repair per componenti (caps/general/component_repair.py) -----

    def _entity_of_unit(self, agent: Agent) -> OD_Pair:
        return self.od_by_agent[agent]

    def _entity_key(self, od: OD_Pair) -> int:
        return od.id

    def _entity_option_resources(self, od: OD_Pair) -> set:
        return {r for path_visits in self.paths_by_od[od] for r in self.resources_by_path[path_visits]}

    def _violated_entities(self) -> set:
        return {self.od_by_agent[a] for vr in self.violated_resources for a in self.agents_per_resource.get(vr, ())}

    def _close_units(self, agents, state_before) -> None:
        # gli agenti della componente risolta tornano carico fisso con il cammino appena assegnato
        for a in agents:
            for t, v in enumerate(a.path.visits):
                self.agents_per_resource[(v, t)].add(a)
            self.released_units.discard(a)
            self.locked_units.add(a)

    def _reopen_units(self, agents, state_before) -> None:
        # gli agenti tornano rilasciati: il loro cammino attuale non occupa più capacità
        for a in agents:
            for t, v in enumerate(a.path.visits):
                key = (v, t)
                self.agents_per_resource[key].discard(a)
                if not self.agents_per_resource[key]:
                    self.agents_per_resource.pop(key)
            self.locked_units.discard(a)
            self.released_units.add(a)

    def _finalize_release(self):
        fixed = set(self.agents) - self.released_units
        used_caps = defaultdict(int)
        for agent in fixed:
            for t, v in enumerate(agent.path.visits):
                used_caps[v, t] += 1
        self.left_caps = {(v, t): self.G.nodes[v]["capacity"] - used_cap for (v, t), used_cap in used_caps.items()}
        self.critical_od_pairs = set(od_pair for od_pair in self.elements if any(agent in self.released_units for agent in od_pair.agents))
