import math
from collections import defaultdict
import multiprocessing as mp

from caps.mcpa.solver.mcpa_heuristic_solver import MCPA_Heuristic_Solver
from caps.mcpa.solver.resource_index import Resource_Index
from caps.general.general_environment import General_Environment, Quadrant
from caps.mcpa.elements.agent import Agent
from caps.mcpa.elements.mcpa_cluster import MCPA_Cluster
from caps.mcpa.elements.pair import OD_Pair
from caps.mcpa.elements.mcpa_parallel import init_mcpa, compute_paths_for_pairs
from utils.instance_generators import sample_pair_uniform, make_hotspots, sample_pair_hotspot


def _build_occ_for_ods(ods) -> dict[int, float]:
    occ: dict[int, float] = {}

    for od in ods:
        b_e = len(od.agents)
        for r, a_er in od.visit_counts.items():
            occ[r] = occ.get(r, 0.0) + (b_e * a_er)

    return occ



class MCPA_Environment(General_Environment):
    def __init__(
        self,
        grid_side: int | None = None,
        max_cluster_size: int | None = None,
        n_quadrants: int | None = None,
        n_pairs_per_quadrant: int | None = None,
        resources_capacity: int | None = None,
        offset: int | None = None,
        k: int | None = None,
        reproducibility_flag: bool | None = True,
        remove_rnd_nodes_flag: bool | None = False,
        remove_percentage: float | None = 0.1,
        seed: int | None = 42,
        sim_method: tuple[str, float| None] | None = ("uniform", None),
        resource_weights: str = "linear",
        instance_file: str | None = None,
        demand_min: int = 5,
        demand_max: int = 5,
        capacity_delta: int = 0,
        partitioner: str = "nj",
        family: str = "quadrants",
        family_params: dict | None = None,
        sim_capacity_cap: bool = False
    ):
        super().__init__(grid_side, max_cluster_size, n_quadrants, n_pairs_per_quadrant, resources_capacity, offset, k,
                         reproducibility_flag, remove_rnd_nodes_flag, remove_percentage, seed, sim_method, resource_weights, instance_file,
                         partitioner=partitioner, family=family, family_params=family_params)

        self.agents: list[Agent] = []
        self.demand_min = demand_min          # agenti per coppia OD estratti uniformemente in [demand_min, demand_max]
        self.demand_max = demand_max
        self.capacity_delta = capacity_delta  # capacità dei nodi (non estremi OD) uniforme in [cap - delta, cap + delta]
        # tetto di capacità sui pesi dei cammini (workflow/specs/option-capacity-weights.md); False = pesi come prima
        self.sim_capacity_cap = sim_capacity_cap

        self._set_environment()


    def _start_parallel(self):
        od_by_quadrant: dict[Quadrant, list[OD_Pair]] = defaultdict(list)
        for od in self.elements:
            q = self.quadrant_by_element_id[od.id]
            od_by_quadrant[q].append(od)

        tasks = list(od_by_quadrant.values())
        # con un solo quadrante (famiglie senza quadranti) divido comunque il lavoro tra i processi
        if len(tasks) < mp.cpu_count():
            all_ods = [od for task in tasks for od in task]
            n_chunks = min(mp.cpu_count(), len(all_ods))
            tasks = [all_ods[i::n_chunks] for i in range(n_chunks)]

        with mp.Pool(
            processes=mp.cpu_count(),
            initializer=init_mcpa,
            initargs=(self.G, self.k, self.sim_method, self.grid_side, self.option_capacities()),
        ) as pool:
            results = pool.map(compute_paths_for_pairs, tasks)

        self.elements = sorted(
            (pair for group in results for pair in group),
            key=lambda pair: pair.id
        )
        self.agents = [a for od in self.elements for a in od.agents]


    def _build_weight(self):
        return {i: len(self.elements[i].agents) for i in range(len(self.elements))}  # ogni coppia OD ha peso n_agents nell'albero filogenetico

    def _build_clusters(self, tree):
        clusters = [
            MCPA_Cluster(idx, [self.elements[i] for i in cluster_node.cluster])
            for idx, cluster_node in enumerate(tree.clusters)
        ]

        self._merge(clusters, lambda c1, c2: c1.n_agents + c2.n_agents)
        self.clusters = clusters


    def _choose_elements(self):
        self._next_agent_id = 0

        if self.family not in ("quadrants", "uniform", "hotspots"):
            raise ValueError(f"family '{self.family}' non supportata")
        if self.family != "quadrants":
            self._nodes = list(self.G.nodes)
            self._node_set = set(self._nodes)
        if self.family == "hotspots":
            self._hotspot_centers, self._hotspot_weights = make_hotspots(self._nodes, self.rng, self.family_params["n_hotspots"])

        if self.n_elements_per_quadrant:
            self._spawn_in_quadrants(
                n_per_quadrant=self.n_elements_per_quadrant,
                maker=lambda q, i: self._make_od_pair(q, i),
                seen_key=lambda od: (od.src, od.dst),
                target_list=self.elements,
                quadrant_by_id=self.quadrant_by_element_id,
                start_id=0,
                seen=set(),
            )
            if self.family_params.get("demand_per_block") == "balanced":
                self._balance_block_demands()

        self._set_capacities()
        self._start_parallel()

    def _balance_block_demands(self):
        """
        Domanda bilanciata per blocco (family_params["demand_per_block"] = "balanced", prova di scala, Task 12): in ogni
        quadrante le coppie ricevono, in ordine casuale, i valori demand_min, ..., demand_max ripetuti lo stesso numero di
        volte. Ogni coppia ha quindi domanda uniforme in [demand_min, demand_max], ma ogni blocco porta esattamente
        n * (demand_min + demand_max) / 2 agenti: con la domanda estratta coppia per coppia metà dei blocchi supererebbe
        M* (che nel CPA si misura in agenti) e la partizione dovrebbe spezzarli. Gli agenti si rinumerano in ordine di
        coppia. Se il numero di coppie non è multiplo del numero di valori, le coppie in avanzo ricevono valori simmetrici
        attorno alla media (la media, poi media - 1 e media + 1, ...), così il totale resta esatto (Task 12.3).
        """
        values = list(range(self.demand_min, self.demand_max + 1))
        by_quadrant: dict[Quadrant, list[OD_Pair]] = defaultdict(list)
        for od in self.elements:
            by_quadrant[self.quadrant_by_element_id[od.id]].append(od)
        demand = {}
        for pairs in by_quadrant.values():      # ordine di inserimento: deterministico
            block = values * (len(pairs) // len(values)) + self._symmetric_fill(len(pairs) % len(values))
            self.rng.shuffle(block)
            demand.update({od.id: d for od, d in zip(pairs, block)})
        next_id = 0
        for od in self.elements:
            od.agents = [Agent(i) for i in range(next_id, next_id + demand[od.id])]
            next_id += demand[od.id]
        self._next_agent_id = next_id

    def _symmetric_fill(self, r: int) -> list[int]:
        """
        r valori (r < numero di valori della domanda) con somma r * media: la media se r è dispari, poi coppie
        media - j, media + j con j = 1, 2, ... Serve una media intera (demand_min + demand_max pari), se r > 0.
        """
        if r == 0:
            return []
        if (self.demand_min + self.demand_max) % 2:
            raise ValueError(f"domanda bilanciata: {r} coppie in avanzo e media non intera "
                             f"({self.demand_min}-{self.demand_max})")
        mean = (self.demand_min + self.demand_max) // 2
        out = [mean] if r % 2 else []
        j = 1
        while len(out) < r:
            out += [mean - j, mean + j]
            j += 1
        return out

    def _make_od_pair(self, quadrant: Quadrant, id_pair: int) -> OD_Pair:
        if self.family == "uniform":
            src, dst = sample_pair_uniform(self.G, self._nodes, self.rng, self.family_params.get("L_min"), self.family_params.get("L_max"))
        elif self.family == "hotspots":
            src, dst = sample_pair_hotspot(self._nodes, self._node_set, self.rng, self._hotspot_centers, self._hotspot_weights,
                                           self.family_params["sigma"], self.family_params.get("noise", 0.0))
        else:
            top, left = quadrant[0]
            bottom, right = quadrant[1]
            row_range = range(top, bottom + 1)
            col_range = range(left, right + 1)

            while True:
                src = (self.rng.choice(row_range), self.rng.choice(col_range))
                dst = (self.rng.choice(row_range), self.rng.choice(col_range))
                if src == dst:
                    continue
                if src not in self.G.nodes() or dst not in self.G.nodes():
                    continue
                break

        n_agents = self.rng.randint(self.demand_min, self.demand_max)   # con min = max = 5 equivale al vecchio randrange(5, 6)
        start = self._next_agent_id
        agents = [Agent(i) for i in range(start, start + n_agents)]
        self._next_agent_id += n_agents

        return OD_Pair(id_pair, src, dst, agents)


    def _set_capacities(self):
        # capacity_max (facoltativo, prova di scala): capacità dei nodi interni intera e uniforme in
        # [resources_capacity, capacity_max]; si estrae dopo le coppie OD, quindi le coppie restano quelle dello stesso seed
        # capacity_per_node = "balanced" (Task 12.3): i valori resources_capacity, ..., capacity_max ripetuti lo stesso
        # numero di volte sui nodi interni di ogni blocco, in ordine casuale (i nodi in avanzo ricevono valori distinti
        # estratti a caso): capacità media dei nodi interni fissata blocco per blocco, come r nei CFL. Gruppi in
        # _capacity_groups; con un solo blocco che copre la griglia (stress test) c'è un solo gruppo
        capacity_max = self.family_params.get("capacity_max")
        balanced = self.family_params.get("capacity_per_node") == "balanced"
        if capacity_max is not None and (self.capacity_delta > 0 or capacity_max < self.resources_capacity):
            raise ValueError("capacity_max richiede capacity_delta = 0 e capacity_max >= resources_capacity")
        if balanced and capacity_max is None:
            raise ValueError("capacity_per_node = 'balanced' richiede capacity_max")
        od_nodes = {node for od_pair in self.elements for node in (od_pair.src, od_pair.dst)}
        V = list(self.G.nodes)
        for v in V:
            self.G.nodes[v]['capacity'] = 0

        for od_pair in self.elements:
            k = len(od_pair.agents)
            self.G.nodes[od_pair.src]['capacity'] += k
            self.G.nodes[od_pair.dst]['capacity'] += k

        balanced_capacity = None
        if balanced:
            values = list(range(self.resources_capacity, capacity_max + 1))
            balanced_capacity = {}
            for nodes in self._capacity_groups([v for v in V if v not in od_nodes]):
                block = values * (len(nodes) // len(values)) + self.rng.sample(values, len(nodes) % len(values))
                self.rng.shuffle(block)
                balanced_capacity.update(zip(nodes, block))

        for v in V:
            if v not in od_nodes:
                if balanced_capacity is not None:
                    self.G.nodes[v]["capacity"] = balanced_capacity[v]
                elif capacity_max is not None:
                    self.G.nodes[v]["capacity"] = self.rng.randint(self.resources_capacity, capacity_max)
                elif self.capacity_delta > 0:
                    delta = self.rng.randint(-self.capacity_delta, self.capacity_delta)
                    self.G.nodes[v]["capacity"] = max(1, self.resources_capacity + delta)
                else:
                    self.G.nodes[v]["capacity"] = self.resources_capacity
            else:
                # estremi OD: capacità aumentata fino a contenere i propri agenti, ma mai inferiore a quella base della rete
                self.G.nodes[v]["capacity"] = max(self.resources_capacity, self.G.nodes[v]["capacity"])

    def _capacity_groups(self, nodes: list) -> list[list]:
        """
        Gruppi di nodi per il bilanciamento della capacità (Task 12.3), ognuno nell'ordine di nodes: un gruppo per
        blocco, nell'ordine di self.quadrants, poi i nodi che non stanno in nessun blocco (righe e colonne libere degli
        offset negativi). Un nodo in più blocchi (offset positivi) va al blocco con il centro più vicino; a parità di
        distanza al primo nell'ordine. Gruppi vuoti esclusi.
        """
        owner = {}      # nodo -> (distanza² dal centro, indice del blocco)
        for idx, ((top, left), (bottom, right)) in enumerate(self.quadrants):
            ci, cj = (top + bottom) / 2, (left + right) / 2
            for i in range(top, bottom + 1):
                for j in range(left, right + 1):
                    d = (i - ci) ** 2 + (j - cj) ** 2
                    if (i, j) not in owner or d < owner[(i, j)][0]:
                        owner[(i, j)] = (d, idx)
        groups: dict[int, list] = defaultdict(list)
        for v in nodes:
            groups[owner[v][1] if v in owner else len(self.quadrants)].append(v)
        return [groups[k] for k in sorted(groups)]


    def solve_clusters(self):
        resource_weights = self._compute_resource_weights() if self.resource_weights != "uniform" else {}

        index = Resource_Index(self.G)
        self._solve_clusters(
            OD_Pair.compute_similarity,
            lambda env, c: MCPA_Heuristic_Solver(env.G, c.elements, index=index),
            post_fn=None,
            resource_weights=resource_weights
        )


    # ----- risorse delle impronte (OD_Pair.build_visits_count): numeri interi t * grid_side² + i * grid_side + j -----

    def option_capacities(self) -> list[float] | None:
        """Capacità dei nodi da passare a OD_Pair.build_visits_count: None se il tetto sui pesi è spento."""
        return self._node_capacities() if self.sim_capacity_cap else None


    def _node_capacities(self) -> list[float]:
        """Capacità di ogni nodo della griglia nell'ordine i * grid_side + j: la risorsa r usa il nodo r % grid_side²."""
        nodes = self.G.nodes
        return [float(nodes[i, j]["capacity"]) if (i, j) in nodes else 0.0
                for i in range(self.grid_side) for j in range(self.grid_side)]


    def _compute_resource_weights(self) -> dict[int, float]:
        D = defaultdict(float)
        for od in self.elements:
            b_e = len(od.agents)
            for r, a_er in od.visit_counts.items():
                D[r] += b_e * a_er

        weights = {}
        capacity = self._node_capacities()
        n_nodes = len(capacity)
        for r, d_val in D.items():
            ratio = d_val / capacity[r % n_nodes]

            if self.resource_weights == "linear":
                w = ratio
            elif self.resource_weights == "exponential":
                w = math.exp(ratio - 1.0)
            else:
                w = 1.0

            weights[r] = w
        return weights


    def _congestion_from_occ(self, occ: dict[int, float]) -> tuple[float, float]:
        capacity = self._capacity_by_node
        n_nodes = len(capacity)
        E_abs = 0.0
        R_max = 0.0

        for r, occ_val in occ.items():
            cap = capacity[r % n_nodes]
            ratio = occ_val / cap

            if ratio > R_max:
                R_max = ratio

            if occ_val > cap:
                E_abs += (occ_val - cap)

        return E_abs, R_max



    def _ensure_expected_occupancy_cache(self) -> None:
        if self._cluster_occ_cache is not None:
            return

        self._capacity_by_node = self._node_capacities()
        self._cluster_occ_cache = []
        occ_global = defaultdict(float)

        self._cluster_mass_cache = [float(cluster.n_agents) for cluster in self.clusters]
        self._global_mass_cache = float(len(self.agents))

        for cluster in self.clusters:
            occ_c = _build_occ_for_ods(cluster.elements)
            self._cluster_occ_cache.append(occ_c)
            for k, v in occ_c.items():
                occ_global[k] += v

        self._global_occ_cache = dict(occ_global)


    def _get_active_resource_capacities(self) -> dict[int, float]:
        n_nodes = len(self._capacity_by_node)
        return {r: self._capacity_by_node[r % n_nodes] for r in self._global_occ_cache}


    def _compute_flexibility_metrics(self, occ_global: dict[int, float], cap_dict: dict[int, float]) -> tuple[float, float, float]:
        n_active_res = len(occ_global)
        if n_active_res == 0 or not self.elements:
            return 0.0, 0.0, 0.0

        n_elements = len(self.elements)
        total_options_breadth = 0
        guaranteed_safe_entities = 0

        # risorse la cui occupazione attesa supera la capacità: un path che ne usa una non è garantito
        unsafe = {r for r, occ in occ_global.items() if occ > cap_dict.get(r, float('inf'))}
        side, n_nodes = self.grid_side, self.grid_side ** 2

        for od in self.elements:
            # Breadth: numero di nodi spazio-temporali distinti visitati da tutte le opzioni
            if od.visit_counts:
                total_options_breadth += len(od.visit_counts)

            # Slack: C'è almeno un path interamente "sicuro" in all_paths?
            if any(all(t * n_nodes + i * side + j not in unsafe for t, (i, j) in enumerate(path)) for path in od.all_paths):
                guaranteed_safe_entities += 1


        b_opt = (total_options_breadth / n_elements) / n_active_res
        f_slack = guaranteed_safe_entities / n_elements

        total_space = sum(cap_dict.values())
        total_footprint_volume = sum(occ_global.values())
        r_sm = float(total_space / total_footprint_volume) if total_footprint_volume > 0 else 0.0

        return b_opt, f_slack, r_sm


    def _retrieve_instance(self):
        """Forse l'operazione sotto si può fare anche in parallelo"""

        weighting, beta = self.sim_method if self.sim_method else ("uniform", None)
        capacities = self.option_capacities()
        for od in self.elements:
            od.T = len(od.k_shortest_paths[-1]) # funziona se i path sono ordinati dal più corto al più lungo
            od.delay_shortest_paths(od.T)  # popola all_paths
            od.build_visits_count(weighting, beta, self.grid_side, capacities)
        self.agents = [a for od in self.elements for a in od.agents]

        # Da continuare...



    def __str__(self):
        return f"grid side={self.grid_side}   n OD quadrant={self.n_elements_per_quadrant}   n quadrants={self.n_quadrants}   offset={self.offset}   max cluster size={self.max_cluster_size}"


