"""
Repair per componenti (specifica workflow/specs/repair-components.md, decisioni R1–R6 e D1–D6).

Alternativa al repair attuale (un solo modello di riparazione e una sola tolleranza τ per tutta l'istanza), che resta
quello di default. Qui le entità rilasciate si dividono in componenti: due entità stanno nella stessa componente se le
loro opzioni candidate condividono almeno una risorsa (D1, D2). Ogni componente ha la sua τ, le sue risorse rilevanti e
il suo modello di riparazione:

- il rilascio iniziale con τ = 0 è quello di sempre (D3);
- a ogni giro si risolve il modello di ogni componente aperta, dalla più piccola (a parità dall'id più piccolo, R4);
  le componenti non condividono risorse, quindi i modelli sono indipendenti e la divisione è esatta (R2);
- una componente feasible si chiude: le sue unità tornano carico fisso e non si rilasciano più (R3);
- per una componente infeasible si alza la sua τ e si rilascia solo attorno a lei; le componenti che vengono a contatto
  si fondono con τ uguale alla più alta (R4, D4);
- via d'uscita (R3): una componente che esaurisce i rilasci (D5) ed è ancora infeasible riapre le componenti chiuse
  che tocca e si fonde con loro; il repair fallisce solo se in un giro nessuna componente ha fatto progressi (né
  rilasci né riaperture), così una componente bloccata può ancora fondersi con una chiusa riaperta da un'altra;
- ogni modello ha il limite di tempo del solver (1800 s, R5); un modello che non chiude per tempo fa fallire il repair.

Con una sola componente le operazioni sono quelle del repair attuale (R6).

La classe espone gli stessi attributi del solver usati dai runner (status, model_times, resolution_times) più quelli
propri della prova (D6).
"""
import time


class _Component:
    def __init__(self, entities: set, tol: float, relevant: set):
        self.entities = entities     # entità (coppie OD o clienti) con unità rilasciate o in violazione
        self.tol = tol
        self.relevant = relevant     # risorse rilevanti della componente: crescono come nel repair attuale
        self.units = set()           # unità rilasciate della componente (fissate quando si chiude)
        self.state_before = None     # stato delle unità prima della chiusura (per la riapertura, CFL)


class Component_Repair:
    def __init__(self, critical_resources, make_solver, after_release=None):
        """
        critical_resources: oggetto General_Critical_Resources appena creato (prima di ogni rilascio).
        make_solver(entities): solver del modello di riparazione limitato alle entità della componente, con
            initial_release=False.
        after_release(): da chiamare dopo ogni rilascio (CFL: chiusura delle facility rimaste vuote, come nel repair
            attuale); None se non serve.
        """
        self.cr = critical_resources
        self.make_solver = make_solver
        self.after_release = after_release

        self.status = None
        self.model_times: list[float] = []
        self.resolution_times: list[float] = []
        self.component_times: list[float] = []   # tempo di ogni modello risolto (costruzione + soluzione)
        self.n_initial_components = 0
        self.n_merges = 0
        self.n_reopens = 0
        self.max_tol = 0
        self.released_ever = set()                # tutte le unità rilasciate almeno una volta (metrica del confronto)
        self.closed: list[_Component] = []

    # ------------------------------------------------------------------ componenti

    def _key(self, entity) -> int:
        return self.cr._entity_key(entity)

    def _order(self, comps: list[_Component]) -> list[_Component]:
        return sorted(comps, key=lambda c: (len(c.entities), min(self._key(e) for e in c.entities)))

    def _group(self, entities: set) -> list[set]:
        """Componenti connesse delle entità: due entità sono collegate se le loro opzioni condividono una risorsa."""
        parent = {e: e for e in entities}

        def find(e):
            while parent[e] is not e:
                parent[e] = parent[parent[e]]
                e = parent[e]
            return e

        owner = {}
        for e in sorted(entities, key=self._key):
            for r in self.cr._entity_option_resources(e):
                o = owner.setdefault(r, e)
                if o is not e:
                    ro, re = find(o), find(e)
                    if ro is not re:
                        parent[re] = ro
        groups = {}
        for e in entities:
            groups.setdefault(find(e), set()).add(e)
        return list(groups.values())

    def _rebuild(self, old: list[_Component], extra_entities: set) -> list[_Component]:
        """
        Componenti aperte dopo un rilascio: entità delle unità rilasciate (non chiuse) più extra_entities. Ogni componente
        nuova eredita τ (la più alta) e risorse rilevanti (unione) dalle componenti vecchie con cui ha entità in comune.
        """
        units_by_entity = {}
        for u in self.cr.released_units:
            units_by_entity.setdefault(self.cr._entity_of_unit(u), set()).add(u)
        entities = set(units_by_entity) | extra_entities
        for c in old:
            entities |= c.entities
        new = []
        for group in self._group(entities):
            parents = [c for c in old if c.entities & group]
            if len(parents) > 1:
                self.n_merges += len(parents) - 1
            tol = max((c.tol for c in parents), default=self.cr.current_tol)
            relevant = set().union(*(c.relevant for c in parents)) if parents else set()
            for e in group:
                relevant |= self.cr._entity_option_resources(e)
            comp = _Component(group, tol, relevant)
            comp.units = {u for e in group for u in units_by_entity.get(e, ())}
            new.append(comp)
        return new

    # ------------------------------------------------------------------ giri

    def _release_round(self, comp: _Component) -> bool:
        """Alza la τ della componente e rilascia attorno a lei. Ritorna False se non c'è più nulla da rilasciare (D5)."""
        cr = self.cr
        start = time.perf_counter()
        # i residui sono già aggiornati: ricalcolati all'inizio della fase dei rilasci e poi mantenuti dai rilasci stessi
        cr.violated_resources = {r for r, res in cr.residuals.items() if res < 0}
        for e in cr._violated_entities():
            comp.relevant |= cr._entity_option_resources(e)
        cr.relevant_resources = comp.relevant
        cr.current_tol = comp.tol
        before = len(cr.released_units)
        if not cr._raise_tol(comp.relevant, start):
            return False
        cr.release_units(finalize=False)   # _finalize_release una volta alla fine del giro
        comp.tol = cr.current_tol
        self.max_tol = max(self.max_tol, comp.tol)
        if self.after_release is not None:
            self.after_release()
        self.released_ever |= cr.released_units
        return len(cr.released_units) > before

    def _reopen_touching(self, comp: _Component) -> bool:
        """Via d'uscita (R3): riapre le componenti chiuse che toccano comp e le fonde con lei."""
        touching = [c for c in self.closed
                    if any(r in comp.relevant for e in c.entities for r in self.cr._entity_option_resources(e))]
        if not touching:
            return False
        for c in touching:
            self.cr._reopen_units(c.units, c.state_before)
            self.closed.remove(c)
            comp.entities |= c.entities
            comp.units |= c.units
            comp.relevant |= c.relevant
            comp.tol = max(comp.tol, c.tol)
            self.n_reopens += 1
        self.cr._update_residuals()   # servono subito alle componenti successive del giro
        return True

    def _solve_component(self, comp: _Component) -> str:
        solver = self.make_solver(comp.entities)
        solver._set_model()
        solver._optimize_model()
        self.model_times.append(solver.model_times[-1])
        self.resolution_times.append(solver.resolution_times[-1])
        self.component_times.append(solver.model_times[-1] + solver.resolution_times[-1])
        status = solver.status
        if status == "OPTIMAL":
            comp.state_before = self.cr._units_state(comp.units)
            solver._assign_solutions()
            self.cr._close_units(comp.units, comp.state_before)
            self.closed.append(comp)
        solver.m.dispose()
        return status

    def solve(self):
        start = time.perf_counter()
        try:
            self._solve()
        finally:
            # tempo totale del repair, compresi ricalcolo delle componenti, chiusure e riaperture (usato dai runner per
            # heuristic_time, così il confronto dei tempi con il repair attuale è onesto)
            self.wall_time = time.perf_counter() - start

    def _solve(self):
        cr = self.cr
        initially_violated = cr._violated_entities()   # D3: le loro risorse sono rilevanti come nel repair attuale
        cr.release_units()                              # rilascio iniziale con τ = 0, come nel repair attuale
        if self.after_release is not None:
            self.after_release()
        self.released_ever |= cr.released_units

        open_comps = self._rebuild([], initially_violated)
        self.n_initial_components = len(open_comps)

        while open_comps:
            failed = []
            for comp in self._order(open_comps):
                status = self._solve_component(comp)
                if status == "OPTIMAL":          # componente chiusa in _solve_component
                    continue
                if status != "INFEASIBLE":       # limite di tempo o altro: il repair si ferma (R5)
                    self.status = status
                    return
                failed.append(comp)
            if not failed:
                self.status = "OPTIMAL"
                return

            cr._update_residuals()   # dopo le chiusure del giro
            # il fallimento si decide alla fine del giro: una componente bloccata (niente da rilasciare né da riaprire)
            # può fondersi al giro dopo con una componente chiusa riaperta da un'altra nello stesso giro; il repair si
            # ferma solo se in tutto il giro nessuna componente ha fatto progressi (né rilasci né riaperture)
            progress = False
            for comp in self._order(failed):
                if self._release_round(comp) or self._reopen_touching(comp):
                    progress = True
            if not progress:
                self.status = "INFEASIBLE"
                return
            cr._finalize_release()
            open_comps = self._rebuild(failed, set())
        self.status = "OPTIMAL"
