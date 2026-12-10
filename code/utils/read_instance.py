from pathlib import Path
import networkx as nx
import pandas as pd

from caps.cfl.elements.client import Client
from caps.cfl.elements.facility import Facility


# ----- istanze CFL di letteratura (workflow/specs/literature-instances.md, Task 1) -----
#
# Formati (Readme dei file):
#   "orlib" (OR-Library, Holmberg, Yang): |J| |I|, poi s_j f_j per ogni facility, d_1..d_|I|, poi |J| righe di |I| costi
#            c_ji = costo di TUTTA la domanda del cliente i servita dalla facility j;
#   "tbed"  (TBED1, Test Bed C): |J| |I|, d_1..d_|I|, s_1..s_|J|, f_1..f_|J|, poi |J| righe di |I| costi
#            c_ji = costo per UNITÀ di domanda. Nei file TBED1 300 x 1500 l'intestazione è invertita ("1500 300"): l'ordine
#            giusto si riconosce dal numero di valori nel file.
# Il codice ragiona sempre per unità di domanda (come per le istanze generate): i costi "orlib" si convertono alla
# lettura in c_ji / d_i (decisione L3). Ogni cliente tiene solo le MAX_STORED_FACILITIES facility più economiche
# (decisione L5), come find_nearest_facilities per le istanze generate; il grafo ha solo i nodi di clienti e facility,
# senza archi (il solver usa solo k_facilities, all_facilities e distances_to_facilities dei clienti).

LITERATURE_FORMATS = ("orlib", "tbed")


def _literature_sizes(fmt: str, first: int, second: int, n_values: int, filepath) -> tuple[int, int]:
    # (J, I) che tornano con il numero di valori del file: 2 + 2J + I + J*I in entrambi i formati
    expected = lambda J, I: 2 + 2 * J + I + J * I
    if expected(first, second) == n_values:
        return first, second
    if fmt == "tbed" and expected(second, first) == n_values:
        return second, first        # intestazione invertita (TBED1 300 x 1500)
    raise ValueError(f"File '{filepath}': {n_values} valori, non compatibili con l'intestazione {first} {second} "
                     f"(formato '{fmt}')")


def read_literature_instance(
    filepath: str | Path,
    fmt: str,
    k: int,
    max_stored: int | None = None,
) -> tuple[nx.DiGraph, list[Client], list[Facility]]:
    """
    Legge un'istanza CFL di letteratura nel formato fmt ("orlib" o "tbed"). Restituisce (G, clienti, facility) come gli
    altri lettori: per ogni cliente k_facilities (candidate: le più economiche, finché sono almeno k e la loro capacità
    copre la domanda), all_facilities (le max_stored più economiche, almeno le candidate) e distances_to_facilities
    (costo per unità di domanda verso le facility di all_facilities). Ordine delle facility: costo, poi capacità
    decrescente, poi id (come i lettori precedenti, tolti il 10/12/2026). max_stored = None vuol dire
    MAX_STORED_FACILITIES; per tenere tutte le facility passare max_stored = J.
    """
    import numpy as np
    from caps.cfl.elements.client import MAX_STORED_FACILITIES

    if fmt not in LITERATURE_FORMATS:
        raise ValueError(f"formato '{fmt}' non supportato (usare uno di {LITERATURE_FORMATS})")
    if max_stored is None:
        max_stored = MAX_STORED_FACILITIES

    filepath = Path(filepath)
    # molti file Holmberg finiscono con byte nulli di riempimento: valgono come spazi. Un file con valori in più o in meno
    # (per esempio Holmberg p47, con byte nulli in mezzo e 1029 valori invece di 1012) si ferma al controllo delle
    # dimensioni invece di essere letto a metà come facevano i lettori vecchi
    values = np.array(filepath.read_text().replace("\x00", " ").split(), dtype=np.float64)
    if len(values) < 2:
        raise ValueError(f"File '{filepath}' non valido: contiene meno di 2 valori.")
    J, I = _literature_sizes(fmt, int(values[0]), int(values[1]), len(values), filepath)

    pos = 2
    if fmt == "orlib":
        pairs = values[pos:pos + 2 * J].reshape(J, 2)
        capacities, open_costs = pairs[:, 0], pairs[:, 1]
        pos += 2 * J
        demands = values[pos:pos + I]
        pos += I
    else:
        demands = values[pos:pos + I]
        pos += I
        capacities = values[pos:pos + J]
        pos += J
        open_costs = values[pos:pos + J]
        pos += J
    costs = values[pos:pos + J * I].reshape(J, I)          # costs[j, i]
    if np.any(demands <= 0):
        raise ValueError(f"File '{filepath}': domande non positive")
    if fmt == "orlib":
        costs = costs / demands[np.newaxis, :]              # costo per unità di domanda (L3)

    clients = [Client(i, ("c", i), float(demands[i])) for i in range(I)]
    facilities = [Facility(j, ("f", j), float(capacities[j]), float(open_costs[j])) for j in range(J)]

    G = nx.DiGraph()
    for c in clients:
        G.add_node(c.position, kind="client", demand=c.demand, obj=c)
    for f in facilities:
        G.add_node(f.position, kind="facility", capacity=f.capacity, opening_cost=f.activation_cost, obj=f)

    facility_ids = np.arange(J)
    for i, c in enumerate(clients):
        col = costs[:, i]
        # lexsort ordina per l'ultima chiave, poi le precedenti: costo, capacità decrescente, id
        order = np.lexsort((facility_ids, -capacities, col))
        chosen = []
        cap_sum = 0.0
        for j in order:
            chosen.append(int(j))
            cap_sum += capacities[j]
            if len(chosen) >= k and cap_sum >= c.demand:
                break
        stored = order[:max(max_stored, len(chosen))]
        c.k_facilities = [facilities[j] for j in chosen]
        c.all_facilities = [facilities[int(j)] for j in stored]
        c.distances_to_facilities = {int(j): float(col[j]) for j in stored}

    return G, clients, facilities


def get_sum_from_array_string(arr):
    arr = arr.strip("[]")
    num_arr = arr.split(", ")
    s = 0
    for n in num_arr:
        s += float(n)
    return s

def get_last_from_array_string(arr):
    if not "[" in arr:
        return 0
    arr = arr.strip("[]")
    num_arr = arr.split(", ")
    return float(num_arr[-1])

def get_min_from_array_string(arr):
    arr = arr.strip("[]")
    num_arr = arr.split(", ")
    min_value = float("inf")
    for el in num_arr:
        if float(el) < min_value:
            min_value = float(el)
    return min_value

def get_max_from_array_string(arr):
    arr = arr.strip("[]")
    num_arr = arr.split(", ")
    max_value = float("-inf")
    for el in num_arr:
        if float(el) > max_value:
            max_value = float(el)
    return max_value


def fmt_int(x):
    return f"{int(x)}"


def fmt_float(x):
    if pd.isna(x): return "-"
    return f"{x:.2f}"