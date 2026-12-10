import math
import networkx as nx
from caps.cfl.elements.facility import Facility
from utils import parallel


# facility tenute in memoria per ogni cliente (le più vicine), con la loro distanza: vedi find_nearest_facilities
MAX_STORED_FACILITIES = 100


class Resource_Weights(dict):
    """
    Pesi di competizione per risorsa (come il dizionario usato finora) più i pesi cooperativi in `coop`
    (costi di attivazione nella similarità, workflow/specs/similarity-activation.md). Si usa solo con λ > 0: con λ = 0
    la similarità riceve il dizionario semplice e il calcolo resta quello di prima. Sta qui e non in cfl_environment.py
    perché i processi della similarità importano già questo modulo: con l'avvio "spawn" (Windows) ricostruire l'oggetto
    da cfl_environment.py faceva importare a ogni processo anche NJ e PyTorch (circa 25 s in più a ogni calcolo).
    """
    def __init__(self, weights: dict, coop: dict):
        super().__init__(weights)
        self.coop = coop


class Client:
    def __init__(self, client_id, position, demand):
        self.id = client_id
        self.position = position
        self.demand = demand
        self.k_facilities: list[Facility] = []
        self.all_facilities: list[Facility] = []
        self.shipment_by_facility: dict[int, int] = {}
        self.distances_to_facilities: dict[int, float] = {}
        self.option_weights = {}


    def find_nearest_facilities(
            self,
            G: nx.Graph,
            facilities: list[Facility],
            k: int,
            weight: str | None = None
    ) -> None:
        if weight is None:
            dist_to_nodes = dict(nx.single_source_shortest_path_length(G, self.position))
        else:
            dist_to_nodes = dict(nx.single_source_dijkstra_path_length(G, self.position, weight=weight))

        distances = {
            fac.id: dist_to_nodes.get(fac.position, math.inf)
            for fac in facilities
        }

        ordered = sorted(
            facilities,
            key=lambda fac: (distances[fac.id], -fac.capacity),
        )

        chosen: list[Facility] = []
        cap_sum = 0
        for f in ordered:
            chosen.append(f)
            cap_sum += f.capacity
            if len(chosen) >= k and cap_sum >= self.demand:
                break

        self.k_facilities = chosen
        # si tengono solo le prime MAX_STORED_FACILITIES facility in ordine di distanza (almeno le candidate), con le loro
        # distanze: bastano per le candidate e per le estensioni di k; tenerle tutte costava clienti x facility in memoria
        # (circa 9 GB a q = 49 nella prova di scala MS-CFL, processo ucciso per memoria il 30/11/2026)
        self.all_facilities = ordered[:max(MAX_STORED_FACILITIES, len(chosen))]
        self.distances_to_facilities = {f.id: distances[f.id] for f in self.all_facilities}

    def add_facility(self) -> None:
        self.k_facilities.append(self.all_facilities[len(self.k_facilities)])


    def mean_extra_cost(self) -> float:
        # kappa_e: media su tutte le candidate attuali del costo in più rispetto alla candidata più economica (la più
        # economica conta con 0); è la scala di "exponential" e serve a misurare l'unità dei costi (L10 di
        # workflow/specs/literature-instances.md)
        costs = [self.distances_to_facilities[f.id] for f in self.k_facilities]
        if not costs:
            return 0.0
        c_min = min(costs)
        return sum(c - c_min for c in costs) / len(costs)

    def build_option_weights(self, weighting: str, beta: float | None, cost_unit: float = 1.0):
        raw_weights = {}
        min_dist = min((self.distances_to_facilities[f.id] for f in self.k_facilities), default=0)

        # "exponential_unscaled" (metodo del paper dal 25-11-2026, come in MCPA): costo = distanza in più rispetto alla facility
        # più vicina, in passi di griglia, senza scala (kappa_e = 1).
        # cost_unit (L10 di workflow/specs/literature-instances.md): unità in cui si esprime il costo in più, solo per
        # "exponential_unscaled". Vale 1 per le istanze generate (passo di griglia); per quelle di letteratura è scelta in
        # modo che il costo in più medio sia quello delle istanze generate. Non tocca modelli né costi dei risultati.
        # "exponential", "inverse" (metodo precedente, resta per leggere i run vecchi): la distanza in più è divisa per la distanza
        # in più media tra le candidate del cliente (con candidate tutte equidistanti la scala è 0 e i pesi diventano uniformi)
        extra = [self.distances_to_facilities[f.id] - min_dist for f in self.k_facilities]
        if weighting == "exponential_unscaled":
            if not cost_unit > 0:
                raise ValueError(f"cost_unit deve essere > 0 (ricevuto {cost_unit})")
            scale = cost_unit
        else:
            scale = sum(extra) / len(extra) if extra else 0.0

        for f in self.k_facilities:
            c = (self.distances_to_facilities[f.id] - min_dist) / scale if scale > 0 else 0.0

            if weighting == "uniform":
                w = 1.0
            elif weighting == "inverse":
                w = 1.0 / (c + 1.0)
            elif weighting in ("exponential", "exponential_unscaled"):
                w = math.exp(-beta * c) if beta else math.exp(-c)
            else:
                raise ValueError(f"Weighting '{weighting}' non supportato")

            raw_weights[f.id] = w

        total_weight = sum(raw_weights.values())
        self.option_weights = {f_id: w / total_weight for f_id, w in raw_weights.items()}



    def __str__(self):
        return f"Client: {self.id} position: {self.position} demand: {self.demand} facilities: {[f.id for f in self.k_facilities]}"

    def __eq__(self, other):
        return isinstance(other, Client) and self.id == other.id

    def __hash__(self):
        return hash(self.id)


    @staticmethod
    def similarity_resource_keys(c):
        # risorse su cui somma compute_similarity: le facility candidate del cliente (indice inverso della similarità)
        return [f.id for f in c.k_facilities]

    @staticmethod
    def compute_similarity(c1, c2):
        ids1 = {f.id for f in c1.k_facilities}
        ids2 = {f.id for f in c2.k_facilities}
        shared_ids = ids1 & ids2

        if not shared_ids:
            return 0.0

        rw = parallel._RESOURCE_WEIGHTS if parallel._RESOURCE_WEIGHTS is not None else {}

        min_demand = min(float(c1.demand), float(c2.demand))

        sim = 0.0
        for f_id in shared_ids:
            w_r = rw.get(f_id, 1.0)  # w(r): peso lineare/esponenziale o 1 se uniform
            # La formula dell'overlap: w(r) * a_e(r) * a_e'(r)
            sim += c1.option_weights[f_id] * c2.option_weights[f_id] * w_r

        # termine cooperativo (costi di attivazione, workflow/specs/similarity-activation.md): presente solo con λ > 0
        # (Resource_Weights, qui sopra); non è moltiplicato per la domanda, perché l'apertura non dipende da essa
        coop = getattr(rw, "coop", None)
        if coop:
            sim_coop = 0.0
            for f_id in shared_ids:
                sim_coop += c1.option_weights[f_id] * c2.option_weights[f_id] * coop.get(f_id, 0.0)
            return min_demand * sim + sim_coop

        return min_demand * sim

