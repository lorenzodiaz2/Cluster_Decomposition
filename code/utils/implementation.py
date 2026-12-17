"""
Scelta dell'implementazione della similarità (Task 2 di workflow/specs/scale-test.md).

- FAST_SIMILARITY = True (default dal 17/12/2026): la similarità si calcola solo sulle coppie che condividono almeno una
  risorsa (indice inverso "risorsa -> entità"); le altre coppie valgono 0. Risultato identico bit per bit a quello della
  versione completa (verificato con le impronte della sonda il 28/11), quindi vale per tutte le campagne.
- FAST_SIMILARITY = False: tutte le coppie, come nelle campagne fatte prima; serve solo alla sonda (scale_probe.py) per il
  confronto. Non è un campo delle impostazioni delle istanze: cambiarla non cambia gli id dei run.

NJ resta quello originale (clustering/nj/nj_torch.py): la versione con meno copie era più lenta sulla GPU e la
precisione singola cambiava alcune partizioni per circa il 28% di tempo in meno; tolte il 28/11 (H22).
"""

FAST_SIMILARITY = True


def configure(fast_similarity: bool | None = None):
    global FAST_SIMILARITY
    if fast_similarity is not None:
        FAST_SIMILARITY = bool(fast_similarity)


def describe() -> dict:
    """Implementazione in uso, da registrare insieme ai risultati."""
    return {"impl_fast_similarity": FAST_SIMILARITY}
