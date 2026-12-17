from collections import defaultdict
import math
import networkx as nx
import heapq

from caps.mcpa.elements.agent import Agent
from caps.general.general_critical_resources import General_Critical_Resources
from caps.mcpa.elements.pair import OD_Pair


class MCPA_Critical_Resources(General_Critical_Resources):
    def __init__(
        self,
        G: nx.Graph,
        od_pairs: list[OD_Pair],
        option_weighting: tuple = ("exponential", 1.0)
    ):
        self.G = G
        # score dei rilasci: "current" = score di sempre; "elastic" = score del repair elastico (E10 di
        # workflow/specs/repair-elastic.md), impostato dal solver con repair_mode = "elastic" prima del rilascio iniziale
        self.score_mode = "current"
        # pesi delle opzioni dello score elastico: stessa forma delle probabilità delle opzioni della similarità
        # (OD_Pair.build_visits_count), quindi (weighting, beta) dell'ambiente
        self.option_weighting = option_weighting
        self._option_weights_cache: dict = {}
        super().__init__(od_pairs)

        self.critical_od_pairs = set()
        self.violated_od_pairs = set()


    def _compute_residuals(self):
        self.capacities = {v: self.G.nodes[v]["capacity"] for v in self.G.nodes}
        self.agents_per_resource = defaultdict(set)
        self.agents = [a for od in self.elements for a in od.agents]
        for a in self.agents:
            for t, v in enumerate(a.path):
                self.agents_per_resource[v, t].add(a)

        return {(v, t): (self.capacities[v] - len(agents)) for (v, t), agents in self.agents_per_resource.items()}


    def _compute_relevant_resources(self):
        self.od_by_agent = {a: od for od in self.elements for a in od.agents}

        self.violated_od_pairs = {
            self.od_by_agent[a]
            for vr in self.violated_resources
            for a in self.agents_per_resource.get(vr, ())
        }
        # coppie OD coinvolte: quelle in violazione e quelle con agenti già rilasciati (le risorse rilevanti si allargano)
        involved = self.violated_od_pairs | {self.od_by_agent[a] for a in self.released_units}
        if not involved:
            return None

        return {(v, t) for od in involved for path in od.all_paths for t, v in enumerate(path)}


    def _compute_score(self, candidate: Agent):
        if self.score_mode == "elastic":
            return self._compute_score_elastic(candidate)
        return self._compute_score_current(candidate)


    def _option_weights(self, od: OD_Pair) -> list[float]:
        """
        π(o) dei cammini candidati della coppia OD, nello stesso ordine di all_paths: ∝ peso del ritardo in più rispetto
        al cammino minimo, normalizzati sui cammini della coppia (come in OD_Pair.build_visits_count, ma sui cammini
        attuali: dopo un'estensione dell'orizzonte da parte dei cluster i pesi della similarità non vengono ricalcolati).
        """
        paths = od.all_paths
        cached = self._option_weights_cache.get(od)
        if cached is not None and len(cached) == len(paths):
            return cached
        weighting, beta = self.option_weighting
        min_len = len(od.k_shortest_paths[0])
        raw = []
        for visits in paths:
            c = len(visits) - min_len
            if weighting == "uniform":
                w = 1.0
            elif weighting == "inverse":
                w = 1.0 / (c + 1.0)
            elif weighting in ("exponential", "exponential_unscaled"):
                w = math.exp(-beta * c)
            else:
                raise ValueError(f"'{weighting}' non supportato nello score elastico")
            raw.append(w)
        total = sum(raw)
        weights = [w / total for w in raw]
        self._option_weights_cache[od] = weights
        return weights


    def _compute_score_elastic(self, candidate: Agent):
        """
        Score del repair elastico (E10 di workflow/specs/repair-elastic.md), tupla confrontata in ordine lessicografico
        (vince la più grande):
          1. Σ π(o) sulle alternative libere: un'alternativa è libera se tutte le sue risorse hanno capacità residua ≥ 1
             (+1 sulle risorse del cammino attuale, che il rilascio libererebbe); le versioni ritardate lunghe pesano poco
          2. -(minore aumento di ritardo tra le alternative libere)
          3. numero di risorse critiche sul cammino attuale (nei giri elastici: risorse con d_r > 0)
          4. -id dell'agente: spareggio finale deterministico
        """
        a_visits = candidate.path
        own = {(v, t) for t, v in enumerate(a_visits)}
        od = self.od_by_agent[candidate]
        weights = self._option_weights(od)
        residuals = self.residuals

        mass = 0.0
        best_increase = float("inf")
        for visits, w in zip(od.all_paths, weights):
            if visits == a_visits:
                continue
            for r in zip(visits, range(len(visits))):
                res = residuals.get(r)
                if res is None:
                    res = self._residual_without_entry(r)
                if res < 1 and (res < 0 or r not in own):
                    break
            else:                   # nessuna risorsa piena: alternativa libera
                mass += w
                best_increase = min(best_increase, len(visits) - len(a_visits))

        n_critical = len(own & self.critical_resources)
        return mass, -best_increase, n_critical, -candidate.id


    def _compute_score_current(self, candidate: Agent):
        """
        Ritorna una tupla confrontata in ordine lessicografico (vince la più grande):
          1. score: max sulle alternative del residuo minimo lungo l'alternativa (+1 sui nodi condivisi con il path attuale)
          2. numero di risorse critiche sul path attuale: rilasciarlo alleggerisce più violazioni insieme
          3. -(aumento di ritardo) verso l'alternativa che determina lo score (a parità di residuo minimo, la più corta)
          4. -id dell'agente: spareggio finale deterministico
        """
        a_visits = candidate.path
        own = {(v, t) for t, v in enumerate(a_visits)}  # risorse che il candidato libererebbe
        alternatives = (path for path in self.od_by_agent[candidate].all_paths if path != a_visits)

        score = float("-inf")
        best_len = None
        for alternative in alternatives:
            alt_len = len(alternative)
            _min = float("inf")
            for r in zip(alternative, range(alt_len)):
                res = self.residuals.get(r)
                if res is None:
                    res = self._residual_without_entry(r)
                if r in own:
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


    def _residual_without_entry(self, resource) -> int:
        # risorsa che non è in residuals: capacità meno gli agenti che la usano (di norma nessuno)
        return self.capacities[resource[0]] - len(self.agents_per_resource.get(resource, ()))


    def _get_candidates(self, resource):
        return self.agents_per_resource.get(resource, ())

    def _recompute(self, agent: Agent):
        for t, v in enumerate(agent.path):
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

    # ----- repair elastico (workflow/specs/repair-elastic.md) -----

    def _residual_of(self, resource) -> float:
        # le risorse senza agenti fissi escono da residuals: il loro residuo è la capacità piena
        return self.residuals.get(resource, self.capacities[resource[0]])

    def _unit_resources(self, agent: Agent):
        # rilasciare un agente libera un'unità su tutte le risorse del suo cammino
        return [(v, t) for t, v in enumerate(agent.path)]

    # ----- repair per componenti (caps/general/component_repair.py) -----

    def _entity_of_unit(self, agent: Agent) -> OD_Pair:
        return self.od_by_agent[agent]

    def _entity_key(self, od: OD_Pair) -> int:
        return od.id

    def _entity_option_resources(self, od: OD_Pair) -> set:
        return {(v, t) for path in od.all_paths for t, v in enumerate(path)}

    def _violated_entities(self) -> set:
        return {self.od_by_agent[a] for vr in self.violated_resources for a in self.agents_per_resource.get(vr, ())}

    def _close_units(self, agents, state_before) -> None:
        # gli agenti della componente risolta tornano carico fisso con il cammino appena assegnato
        for a in agents:
            for t, v in enumerate(a.path):
                self.agents_per_resource[(v, t)].add(a)
            self.released_units.discard(a)
            self.locked_units.add(a)

    def _reopen_units(self, agents, state_before) -> None:
        # gli agenti tornano rilasciati: il loro cammino attuale non occupa più capacità
        for a in agents:
            for t, v in enumerate(a.path):
                key = (v, t)
                self.agents_per_resource[key].discard(a)
                if not self.agents_per_resource[key]:
                    self.agents_per_resource.pop(key)
            self.locked_units.discard(a)
            self.released_units.add(a)

    def _finalize_release(self):
        # capacità residua delle risorse con agenti fissi (agents_per_resource contiene solo quelli)
        self.left_caps = {(v, t): self.capacities[v] - len(agents) for (v, t), agents in self.agents_per_resource.items() if agents}
        self.critical_od_pairs = {self.od_by_agent[a] for a in self.released_units}
