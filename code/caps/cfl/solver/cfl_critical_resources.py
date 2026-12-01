import heapq
from collections import defaultdict
from abc import ABC, abstractmethod

from caps.cfl.elements.client import Client
from caps.cfl.elements.facility import Facility
from caps.general.general_critical_resources import General_Critical_Resources


class CFL_Critical_Resources(General_Critical_Resources, ABC):
    def __init__(
        self,
        clients: list[Client],
        facilities: list[Facility]
    ):
        self.facilities = facilities

        self.fac_by_id: dict[int, Facility] = {f.id: f for f in facilities}
        self.client_by_id: dict[int, Client] = {c.id: c for c in clients}

        # per sapere da quale facility sto togliendo nel passo corrente
        self._current_fid: int | None = None

        self.removed_units_by_client: dict[int, int] = defaultdict(int)

        super().__init__(clients)

        self.critical_clients: set[Client] = set()


    def _compute_residuals(self):
        return {f.id: f.capacity - sum(f.shipment_by_client.values()) for f in self.facilities}


    def _compute_relevant_resources(self):
        violated_clients_ids = set()
        for fid in self.violated_resources:
            for cid, q in self.fac_by_id[fid].shipment_by_client.items():
                if q > 0:
                    violated_clients_ids.add(cid)

        # clienti coinvolti: quelli in violazione e quelli già rilasciati (le risorse rilevanti si allargano)
        involved_ids = violated_clients_ids | set(self.released_units)
        if not involved_ids:
            return None

        rel = set()
        for cid in involved_ids:
            rel.update(f.id for f in self.client_by_id[cid].k_facilities)

        return rel


    def _get_candidates(self, resource_id: int):
        self._current_fid = resource_id
        f = self.fac_by_id[resource_id]
        return [self.client_by_id[cid] for cid, q in f.shipment_by_client.items() if q > 1e-6]


    def _update_residuals(self):
        self.residuals = self._compute_residuals()

    def _finalize_release(self):
        self.left_caps = {fid: max(0, r) for fid, r in self.residuals.items()}
        self.critical_clients = {self.client_by_id[cid] for cid in self.released_units}


    def _post_residual_update(self, fid: int, new_residual: float) -> None:
        self.residuals[fid] = new_residual

        # 5) aggiorna critical_resources + heap (lazy heap)
        if self.relevant_resources is not None and fid not in self.relevant_resources:
            self.critical_resources.discard(fid)
            return

        if new_residual < self.current_tol:
            heapq.heappush(self._heap, (new_residual, fid))
        else:
            self.critical_resources.discard(fid)

    # ----- repair elastico (workflow/specs/repair-elastic.md) -----

    def released_amount(self) -> float:
        # nel CFL il progresso si misura sulla domanda rilasciata (nel caso divisibile un cliente si rilascia a più riprese)
        return sum(self.removed_units_by_client.values())

    def _unit_resources(self, candidate: Client):
        # il rilascio tocca solo la facility da cui si rilascia (impostata da _get_candidates)
        return [self._current_fid]

    # ----- repair per componenti (caps/general/component_repair.py) -----

    def _unit_key(self, candidate: Client) -> int:
        return candidate.id   # released_units contiene gli id dei clienti

    def _entity_of_unit(self, cid: int) -> Client:
        return self.client_by_id[cid]

    def _entity_key(self, client: Client) -> int:
        return client.id

    def _entity_option_resources(self, client: Client) -> set:
        return {f.id for f in client.k_facilities}

    def _violated_entities(self) -> set:
        return {self.client_by_id[cid] for fid in self.violated_resources
                for cid, q in self.fac_by_id[fid].shipment_by_client.items() if q > 0}

    def _units_state(self, cids):
        # spedizioni e quantità rilasciate prima che la repair della componente assegni i clienti: servono per riaprirla
        return {cid: (dict(self.client_by_id[cid].shipment_by_facility), self.removed_units_by_client.get(cid, 0))
                for cid in cids}

    def _close_units(self, cids, state_before) -> None:
        # le spedizioni assegnate dalla repair (additive) restano: i clienti tornano parte fissa
        for cid in cids:
            self.released_units.discard(cid)
            self.removed_units_by_client.pop(cid, None)
            self.critical_clients.discard(self.client_by_id[cid])
            self.locked_units.add(cid)

    def _reopen_units(self, cids, state_before) -> None:
        # si tolgono le spedizioni aggiunte dalla repair della componente e si rilascia di nuovo la stessa quantità
        for cid in cids:
            client = self.client_by_id[cid]
            before, removed = state_before[cid]
            for fid, q in list(client.shipment_by_facility.items()):
                added = q - before.get(fid, 0)
                if added <= 1e-9:
                    continue
                f = self.fac_by_id[fid]
                new = q - added
                if new <= 1e-9:
                    client.shipment_by_facility.pop(fid, None)
                    f.shipment_by_client.pop(cid, None)
                else:
                    client.shipment_by_facility[fid] = new
                    f.shipment_by_client[cid] = new
            self.removed_units_by_client[cid] = removed
            self.released_units.add(cid)
            self.critical_clients.add(client)
            self.locked_units.discard(cid)

    @abstractmethod
    def _recompute(self, candidate):
        raise NotImplementedError

    @abstractmethod
    def _compute_score(self, candidate):
        raise NotImplementedError



















