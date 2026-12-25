"""T112. Reusable conditional scores of completed sections under shared regimes."""

from fractions import Fraction as F

from physical import LEVELS


def entries(graph, node, offset, bins=None):
    """Per-regime gains relative to leaving an eligible candidate outside the result.

    A regime impossible at this prefix has zero weight in every ancestor. It
    still participates in the feasibility graph. Use p=0 for its payoff entry.
    """
    q = graph.q
    mass = node.evidence.mass
    out = []
    for i in sorted(node.frame.eligible):
        positive = [F() for _ in mass]
        for w in node.possible:
            atom = graph.worlds[w]
            if atom.truth[i]:
                for j, x in enumerate(atom.mass):
                    positive[j] += x
        score = []
        for a, b in zip(positive, mass, strict=True):
            p = a / b if b else F()
            if bins is not None:
                p = F((p * bins) // 1, bins)
            score.append((q.tp + q.fn + q.fp) * p - q.fp)
        out.append((tuple(score), offset + i))
    return tuple(out)


def retain(items, k):
    """Canonical queue. Equal scores use a stable order and keep distinct identities."""
    if k == 0:
        return ()
    saved = []
    for score, i in sorted(items, key=lambda pair: pair[0], reverse=True):
        if max(score) <= 0:
            continue
        dominators = 0
        for other, _ in saved:
            if all(x >= y for x, y in zip(other, score, strict=True)):
                dominators += 1
                if dominators == k:
                    break
        if dominators < k:
            saved.append((score, i))
    return tuple(saved)


def update(deficits, clauses, offset, frame):
    """One candidate pays toward each applicable clause, only on leaving a section."""
    return tuple(
        max(0, d - sum(i + offset in scope for i in frame.coverage[level])) if d else 0
        for d, (level, scope) in zip(deficits, clauses, strict=True)
    )


def partial(contract):
    clauses = tuple(c for c in contract.needs if c.need < len(c.scope))
    return (
        tuple(c.need for c in clauses),
        tuple((LEVELS.index(c.kind), frozenset(c.scope)) for c in clauses),
    )
