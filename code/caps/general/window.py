"""
Passo a finestre (workflow/specs/improvement-neighbourhoods.md, revisione del 12/12/2026, W1–W6). Parte comune a tutti
i problemi, con i concetti comuni: entità, opzioni utilizzabili, risorse delle opzioni, domanda rilasciata, risorse
condivise.

Finestre fisse (stessa spec, "Revisione: finestre fisse M*", F1–F4): la costruzione di una finestra è la stessa, con
dimensione sempre M*; all'inizio di ogni giro l'ordine si ricalcola con il danno di ogni entità (update_order).

Una finestra è un sottoinsieme delle entità della zona del passo di miglioramento (caps/general/improvement.py); il
modello su una finestra è il modello della zona ristretto alle sue entità, con le altre ferme. Qui si calcolano l'ordine
delle entità (distanza dal danno del repair) e la costruzione delle finestre; il ciclo è in General_Solver.
"""
from collections import defaultdict
from dataclasses import replace

from caps.general.improvement import EPS_DEMAND, Improvement_Zone

# colonne in più del passo a finestre, accanto a quelle di NEIGHBOURHOOD_COLUMNS: giri completati e finestre tornate
# indietro perché il costo vero era sopra quello del modello (residui numerici, revisione del code-reviewer del 12/12/2026)
WINDOW_COLUMNS = ("improve_n_passes", "improve_n_restored")


class Window_Plan:
    """
    Ordine delle entità della zona e costruzione delle finestre.
    - entities: le entità del passo (Improvement_Entity, soluzione del repair);
    - zone: la zona calcolata sulla soluzione del repair;
    - option_resources(e, o) = R(o);
    - weight(e) = peso dell'entità, come nel limite M dei cluster (W2.3).
    """

    def __init__(self, entities: list, zone: Improvement_Zone, option_resources, weight):
        by_key = {e.key: e for e in entities}
        self.keys = list(zone.entities)                         # in ordine crescente
        self.weight = {k: weight(by_key[k]) for k in self.keys}
        self.total_weight = sum(self.weight.values())
        self.res_of = {}
        for k in self.keys:
            res = set()
            for o in zone.usable[k]:
                res |= option_resources(by_key[k], o)
            self.res_of[k] = res
        self.users = defaultdict(list)                          # risorsa -> entità della zona, in ordine crescente
        for k in self.keys:
            for r in self.res_of[k]:
                self.users[r].append(k)

        # W2.1: distanza dal danno. Distanza 0 = entità con domanda rilasciata; poi a catena dalle loro risorse e dalle
        # risorse condivise, come nel calcolo della zona
        dist = {k: 0 for k in self.keys if by_key[k].released > EPS_DEMAND}
        seen = set(zone.shared)
        for k in dist:
            seen |= self.res_of[k]
        frontier = set(seen)
        level = 1
        while frontier:
            new = sorted({j for r in frontier for j in self.users.get(r, ()) if j not in dist})
            for j in new:
                dist[j] = level
            frontier = set()
            for j in new:
                for r in self.res_of[j]:
                    if r not in seen:
                        seen.add(r)
                        frontier.add(r)
            level += 1
        missing = [k for k in self.keys if k not in dist]
        if missing:
            raise RuntimeError(f"passo a finestre: entità della zona non raggiungibili dal danno, per esempio {missing[0]}")
        self.distance = dist
        self.order = sorted(self.keys, key=lambda k: (dist[k], k))
        self.rank = {k: i for i, k in enumerate(self.order)}

    def update_order(self, damage: dict) -> None:
        """
        F4: ordine lessicografico per distanza dal danno (dalla più bassa), danno dell'entità (dal più grande), id.
        damage = {key: danno}; l'arrotondamento evita che residui numerici di Gurobi (MS-CFL) decidano un pareggio.
        """
        self.order = sorted(self.keys, key=lambda k: (self.distance[k], -round(damage[k], 6), k))
        self.rank = {k: i for i, k in enumerate(self.order)}

    def first_uncovered(self, covered: set):
        for k in self.order:
            if k not in covered:
                return k
        return None

    def window(self, start, size: float, covered: set = frozenset()) -> list:
        """
        W2.2: finestra a catena dalla partenza lungo le risorse delle opzioni utilizzabili, a livelli (prima le entità più
        vicine alla partenza, a parità l'ordine del piano), finché la prossima entità farebbe superare la dimensione; la
        partenza entra sempre. Ritorna le chiavi in ordine crescente.
        covered (F5): a parità di livello entrano prima le entità che non sono in covered, cioè non ancora viste nel giro.
        """
        chosen = {start}
        load = self.weight[start]
        layer = [start]
        expanded = set()                                        # risorse già esplorate
        while layer:
            nxt = set()
            for k in layer:
                for r in self.res_of[k]:
                    if r in expanded:
                        continue
                    expanded.add(r)
                    for j in self.users[r]:
                        if j not in chosen:
                            nxt.add(j)
            layer = []
            for j in sorted(nxt, key=lambda j: (j in covered, self.rank[j])):
                if load + self.weight[j] > size:
                    return sorted(chosen)
                chosen.add(j)
                load += self.weight[j]
                layer.append(j)
        return sorted(chosen)


def restrict_zone(zone: Improvement_Zone, window: list) -> Improvement_Zone:
    """
    Zona ristretta a una finestra (W1): stesse domanda bloccata, opzioni utilizzabili e soglie (calcolate sulla soluzione
    del repair), entità = la finestra; window = True dice ai modelli dei problemi che le entità della zona fuori dalla
    finestra (anche con domanda rilasciata) restano ferme.
    """
    keys = set(window)
    return replace(zone, entities=sorted(keys), usable={k: zone.usable[k] for k in keys},
                   thresholds={k: zone.thresholds[k] for k in keys if k in zone.thresholds}, window=True)
