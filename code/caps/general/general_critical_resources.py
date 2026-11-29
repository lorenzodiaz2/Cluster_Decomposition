import heapq
import math
import time
from abc import ABC, abstractmethod


class General_Critical_Resources(ABC):
    def __init__(
        self,
        elements: list,
    ):
        start = time.perf_counter()
        self.elements = elements
        self.current_tol = 0
        self.released_units = set()   # serve già qui: le risorse rilevanti dipendono anche dagli elementi rilasciati
        # unità che non si possono rilasciare: solo nel repair per componenti (caps/general/component_repair.py), sono
        # quelle delle componenti già chiuse; nel repair attuale resta vuoto e non cambia nulla
        self.locked_units = set()
        self.residuals = self._compute_residuals()
        self.violated_resources = {r for r, res in self.residuals.items() if res < 0}
        self.critical_resources: set = {r for r, res in self.residuals.items() if res < self.current_tol}
        self.relevant_resources = self._compute_relevant_resources()
        if self.relevant_resources is not None:
            self.critical_resources &= self.relevant_resources

        self.is_initially_feasible = all(res >= 0 for res in self.residuals.values())
        self.scores = {}

        self.left_caps = None

        self._heap = []
        self._build_heap()


        # solo per logging
        self.creation_times = [time.perf_counter() - start]
        self.release_times = []
        self.starting_tol = 0
        self.released_units_per_tol = []
        self.critical_resources_per_tol = [len(self.critical_resources)]



    def release_units(self, finalize: bool = True):
        # finalize = False solo nel repair per componenti, che chiama _finalize_release una volta per giro invece che dopo
        # il rilascio di ogni componente (stesso risultato, meno ricalcoli su tutta l'istanza)
        start = time.perf_counter()
        while self.critical_resources:
            worst_resource = self._pop_worst()
            if worst_resource is None:
                break

            candidates = self._free_candidates(worst_resource)

            if not candidates:
                self.critical_resources.discard(worst_resource)
                continue

            self._assign_scores(candidates)

            if not self.scores:
                self.critical_resources.discard(worst_resource)
                continue

            self._recompute(max(self.scores, key=self.scores.get))

        if finalize:
            self._finalize_release()
        self.release_times.append(time.perf_counter() - start)
        self.released_units_per_tol.append(len(self.released_units))


    def _assign_scores(self, candidates):
        self.scores.clear()
        for candidate in candidates:
            self.scores[candidate] = self._compute_score(candidate)


    def _build_heap(self):
        self._heap = [(self.residuals[resource], resource) for resource in self.critical_resources]
        heapq.heapify(self._heap)


    def _pop_worst(self):
        while self._heap:
            residual, resource = heapq.heappop(self._heap)
            if resource in self.critical_resources and self.residuals.get(resource, float('inf')) == residual:
                return resource
        return None

    def increment_tol(self) -> bool:
        """
        Prepara un nuovo giro di rilasci dopo un modello ridotto infeasible. Ritorna False se non c'è più nulla da rilasciare.
        - le risorse rilevanti si allargano: oltre a quelle degli elementi in violazione, quelle di tutti gli elementi già rilasciati
          (non si restringono mai);
        - la tolleranza non cresce di 1 alla volta ma salta al primo valore che rende critica una risorsa con elementi rilasciabili
          (i valori intermedi non rilascerebbero nulla e farebbero solo risolvere di nuovo lo stesso modello).
        """
        start = time.perf_counter()

        self._update_residuals()
        self.violated_resources = {r for r, res in self.residuals.items() if res < 0}

        new_rel = self._compute_relevant_resources()
        if self.relevant_resources is not None and new_rel is not None:
            new_rel = self.relevant_resources | new_rel
        elif new_rel is None:
            new_rel = self.relevant_resources
        self.relevant_resources = new_rel

        pool = self.relevant_resources if self.relevant_resources is not None else set(self.residuals)
        return self._raise_tol(pool, start)

    def _raise_tol(self, pool, start) -> bool:
        """
        Seconda parte di increment_tol: con le risorse rilevanti già fissate (pool), alza la tolleranza al primo valore
        utile e ricostruisce risorse critiche e heap. Separata perché il repair per componenti la usa con la tolleranza e
        le risorse rilevanti di una sola componente.
        """
        releasable = [res for r, res in self.residuals.items() if r in pool and self._free_candidates(r)]

        # se l'allargamento ha reso critiche nuove risorse si resta alla tolleranza attuale, altrimenti si salta alla successiva utile
        if not any(res < self.current_tol for res in releasable):
            higher = [res for res in releasable if res >= self.current_tol]
            if not higher:
                self.critical_resources = set()
                self._heap = []
                self.creation_times.append(time.perf_counter() - start)
                return False
            self.current_tol = math.floor(min(higher)) + 1

        self.critical_resources = {r for r, res in self.residuals.items() if r in pool and res < self.current_tol}

        self._build_heap()
        self.creation_times.append(time.perf_counter() - start)
        self.critical_resources_per_tol.append(len(self.critical_resources))
        return True

    def _free_candidates(self, resource):
        """Candidati al rilascio su una risorsa, senza le unità bloccate (vuote nel repair attuale: stessi candidati di prima)."""
        candidates = self._get_candidates(resource)
        if self.locked_units:
            candidates = [c for c in candidates if self._unit_key(c) not in self.locked_units]
        return candidates

    # ----- usate solo dal repair per componenti (caps/general/component_repair.py) -----

    def _unit_key(self, candidate):
        """Come un candidato compare in released_units (l'oggetto stesso; il CFL usa l'id del cliente)."""
        return candidate

    def _entity_of_unit(self, unit):
        """Entità a cui appartiene un'unità rilasciata (CPA: coppia OD dell'agente; CFL: il cliente)."""
        raise NotImplementedError

    def _entity_key(self, entity) -> int:
        """Id dell'entità, per un ordine deterministico."""
        raise NotImplementedError

    def _entity_option_resources(self, entity) -> set:
        """Risorse di tutte le opzioni candidate dell'entità."""
        raise NotImplementedError

    def _violated_entities(self) -> set:
        """Entità con unità su risorse in violazione."""
        raise NotImplementedError

    def _units_state(self, units):
        """Stato delle unità prima che una componente si chiuda, se serve per riaprirla (CFL: spedizioni)."""
        return None

    def _close_units(self, units, state_before) -> None:
        """Le unità di una componente risolta tornano carico fisso e non si possono più rilasciare."""
        raise NotImplementedError

    def _reopen_units(self, units, state_before) -> None:
        """Le unità di una componente chiusa tornano rilasciate (via d'uscita del repair per componenti)."""
        raise NotImplementedError

    @abstractmethod
    def _update_residuals(self):
        raise NotImplementedError

    @abstractmethod
    def _recompute(self, candidate):
        raise NotImplementedError

    @abstractmethod
    def _get_candidates(self, resource):
        raise NotImplementedError

    @abstractmethod
    def _compute_score(self, candidate):
        raise NotImplementedError

    @abstractmethod
    def _compute_residuals(self):
        raise NotImplementedError

    @abstractmethod
    def _finalize_release(self):
        raise NotImplementedError

    @abstractmethod
    def _compute_relevant_resources(self):
        raise NotImplementedError