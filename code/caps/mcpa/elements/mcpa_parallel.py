import networkx as nx

from caps.mcpa.elements.shortest_paths import Path_Finder


# ----- calcolo in parallelo dei path candidati delle coppie OD (variabili globali dei processi worker) -----

_FINDER: Path_Finder | None = None
_OPTIONS: tuple = ()            # k, sim_method, grid_side, capacities: argomenti di OD_Pair.compute_k_shortest_paths


def init_mcpa(G: nx.Graph, k: int, sim_method: tuple[str, float | None], grid_side: int,
              capacities: list[float] | None = None):
    # capacities: capacità dei nodi per il tetto sui pesi (None = tetto spento), passate una volta sola a ogni processo
    global _FINDER, _OPTIONS
    _FINDER = Path_Finder(G)
    _OPTIONS = (k, sim_method, grid_side, capacities)


def compute_paths_for_pairs(od_list):
    for od in od_list:
        od.compute_k_shortest_paths(_FINDER, *_OPTIONS)
    return od_list
