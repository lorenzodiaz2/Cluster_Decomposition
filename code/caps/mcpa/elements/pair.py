import math
from caps.mcpa.elements.agent import Agent
from caps.mcpa.elements.shortest_paths import Path_Finder
import utils.parallel as parallel
from caps.general.option_weights import cap_weights_shared_resources, CAPPED

# cammino nel tempo: tupla di nodi della griglia, uno per istante (la posizione t è il nodo occupato al tempo t)
Path = tuple


class OD_Pair:
    def __init__(self, pair_id, src, dst, agents):
        self.id = pair_id
        self.src = src
        self.dst = dst
        self.k_shortest_paths: list[Path] = []
        self.all_paths: list[Path] = []     # k_shortest_paths, poi le versioni con partenza ritardata
        self.agents: list[Agent] = agents
        self.T = 0
        self.visit_counts: dict[int, float] | None = None
        # esito del tetto di capacità sui pesi (caps/general/option_weights.py): None se il tetto è spento
        self.capacity_status: str | None = None

    def __str__(self) -> str:
        return f"id = {self.id}    {self.src} , {self.dst}    ->    {len(self.agents)} agents,    {len(self.k_shortest_paths)} shortest paths"


    def compute_k_shortest_paths(self, finder: Path_Finder, k: int, sim_method, grid_side: int,
                                 capacities: list[float] | None = None) -> None:
        self.k_shortest_paths = [tuple(p) for p in finder.k_shortest_paths(self.src, self.dst, k)]
        self.T = len(self.k_shortest_paths[-1]) ###########################
        self.delay_shortest_paths(self.T)
        weighting, beta = sim_method
        self.build_visits_count(weighting, beta, grid_side, capacities)      ############################


    def delay_shortest_paths(self, T: int) -> None:
        """all_paths con orizzonte T: ogni cammino parte anche in ritardo, finché arriva entro T passi."""
        self.all_paths = list(self.k_shortest_paths)
        for path in self.k_shortest_paths:
            self.all_paths += [(self.src,) * tau + path for tau in range(1, T - len(path) + 2)]


    def build_visits_count(self, weighting: str, beta: float | None, grid_side: int,
                           capacities: list[float] | None = None):
        """
        Impronta della coppia: {risorsa: somma dei pesi delle opzioni che la usano}. La risorsa (nodo (i, j), tempo t) è il
        numero intero t * grid_side² + i * grid_side + j.
        capacities (tetto di capacità, workflow/specs/option-capacity-weights.md): capacità piena di ogni nodo nell'ordine
        i * grid_side + j, oppure None (tetto spento, pesi come prima).
        """
        paths = self.all_paths

        min_len = len(self.k_shortest_paths[0])

        raw_weights = []
        for path in paths:
            c = len(path) - min_len

            if weighting == "uniform":
                w = 1.0
            elif weighting == "inverse":
                w = 1.0 / (c + 1.0)
            elif weighting == "exponential":
                w = math.exp(-beta * c)
            else:
                raise ValueError(f"'{weighting}' NOT supported")

            raw_weights.append(w)

        total_weight = sum(raw_weights)

        sig = {}
        n_nodes = grid_side * grid_side
        for path, w in zip(paths, raw_weights):
            w_norm = w / total_weight
            first = 0
            for i, j in path:
                r = first + i * grid_side + j
                sig[r] = sig.get(r, 0.0) + w_norm
                first += n_nodes

        if capacities is not None:
            sig = self._capped_footprint(sig, paths, raw_weights, total_weight, grid_side, capacities)
        else:
            self.capacity_status = None
        self.visit_counts = sig


    def _capped_footprint(self, sig: dict[int, float], paths, raw_weights, total_weight, grid_side: int,
                          capacities: list[float]) -> dict[int, float]:
        """
        Tetto di capacità sui pesi dei cammini (P1-P2 della spec): l'impronta sig dà già la quota attesa della coppia su ogni
        risorsa, quindi basta un passaggio su sig per sapere se qualche tetto è superato; solo allora si correggono i pesi
        e si ricostruisce l'impronta. Le risorse che possono limitare sono i nodi con capacità < domanda.
        """
        b = len(self.agents)
        n_nodes = grid_side * grid_side
        if all(b * a <= capacities[r % n_nodes] + 1e-9 for r, a in sig.items()):
            self.capacity_status = "unchanged"
            return sig

        weights = [w / total_weight for w in raw_weights]
        option_resources = []
        capacity = {}
        for path in paths:
            rs = []
            first = 0
            for i, j in path:
                node = i * grid_side + j
                c = capacities[node]
                if c < b:
                    r = first + node
                    rs.append(r)
                    capacity[r] = c
                first += n_nodes
            option_resources.append(rs)

        pi, status = cap_weights_shared_resources(weights, b, option_resources, capacity)
        self.capacity_status = status
        if status != CAPPED:
            return sig

        capped = {}
        for path, w in zip(paths, pi):
            first = 0
            for i, j in path:
                r = first + i * grid_side + j
                capped[r] = capped.get(r, 0.0) + w
                first += n_nodes
        return capped


    @staticmethod
    def similarity_resource_keys(od):
        # risorse su cui somma compute_similarity: le coppie (tempo, nodo) dei cammini candidati (indice inverso della
        # similarità); una coppia senza cammini non condivide nulla e ha similarità 0, come in compute_similarity
        return list(od.visit_counts) if od.visit_counts and od.all_paths else []

    @staticmethod
    def compute_similarity(od1, od2) -> float:
        vc1 = od1.visit_counts
        vc2 = od2.visit_counts

        if len(vc1) > len(vc2):
            vc1, vc2 = vc2, vc1

        rw = parallel._RESOURCE_WEIGHTS or {}

        sim = 0.0
        for r, c1 in vc1.items():
            c2 = vc2.get(r)
            if c2:
                w_r = rw.get(r, 1.0)
                sim += c1 * c2 * w_r

        min_demand = min(len(od1.agents), len(od2.agents))

        if len(od1.all_paths) > 0 and len(od2.all_paths) > 0:
            sim = min_demand * sim
        else:
            sim = 0.0
        return sim
