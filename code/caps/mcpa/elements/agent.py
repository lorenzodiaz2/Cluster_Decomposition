# todo spostare la classe in OD_Pair

class Agent:
    """Un agente (unità di domanda) di una coppia OD. Uguaglianza e hash sono quelli dell'oggetto: più veloci negli insiemi."""
    __slots__ = ("id", "path", "delay")

    def __init__(self, agent_id):
        self.id = agent_id
        self.path = None        # cammino assegnato: tupla di nodi, uno per istante
        self.delay = 0

    def __str__(self):
        return f"Agent {self.id}, delay = {self.delay}  ->  {self.path}"
