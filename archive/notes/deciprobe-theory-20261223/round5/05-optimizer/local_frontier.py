"""T109. Compile an observable local policy to its cost distribution and paired loss."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from types import MappingProxyType

from physical import Bill, Missing, Wave
from search import Policy, evaluate, gains

from . import stages
from .contract import Denied


@dataclass(frozen=True)
class Profile:
    # Sorted (total billed, prior mass, mass times conditional loss).
    # Events at zero mass still constrain hard feasibility.
    rows: tuple
    loss: F

    def option(self, name):
        return stages.Option(
            name, tuple(stages.Event(f, p, x / p if p else 0) for f, p, x in self.rows)
        )

    def dominates(self, other):
        """Same entering history. Include the maximum of the entire hard support."""
        if self.loss > other.loss or self.rows[-1][0] > other.rows[-1][0]:
            return False
        i = 0
        difference = F()
        for fee, mass, _ in other.rows:
            while i < len(self.rows) and self.rows[i][0] <= fee:
                difference += self.rows[i][1]
                i += 1
            difference -= mass
            if difference < 0:
                return False
        return True


def _sum(parts):
    combined = {}
    for p in parts:
        for fee, mass, loss in p.rows:
            v, w = combined.get(fee, (F(), F()))
            combined[fee] = v + mass, w + loss
    return Profile(
        tuple((fee, *combined[fee]) for fee in sorted(combined)), sum(p.loss for p in parts)
    )


def _leaf(g, s, answer):
    s.frame.finish(answer)
    paid = s.log.spent
    if paid != Bill(exec=paid.exec):
        raise Missing("B2 stage planning uses only the execution account")
    worlds = tuple(g.worlds[i] for i in s.possible)
    mass = sum(w.mass[0] for w in worlds)
    loss = sum(w.mass[0] * (g.q.tp * sum(w.truth) - g.q.utility(w.truth, answer)) for w in worlds)
    return Profile(((paid.exec, mass, loss),), loss)


def inspect(g, policy):
    """Reconstruct the physical distribution independently from the leaves."""
    todo = [(g.start, policy)]
    profiles = []
    while todo:
        s, p = todo.pop()
        if type(p.move) is not Wave:
            profiles.append(_leaf(g, s, p.move))
            continue
        children = s.edges.get(p.move)
        if not children or children.keys() != p.children.keys():
            raise Denied("MISSING_STAGE_SUPPORT")
        todo.extend((t, p.children[z]) for z, t in children.items())
    return _sum(profiles)


@dataclass(frozen=True)
class Choice:
    policy: Policy
    profile: Profile

    def verify(self, g):
        p = evaluate(g, self.policy)
        if (
            self.profile != inspect(g, p.policy)
            or p.value[0] + self.profile.loss != g.reference_utility()[0]
            or p.cost[0] != sum(x * m for x, m, _ in self.profile.rows)
        ):
            raise Denied("STAGE_SUMMARY_CHANGED")
        return p.policy


@dataclass(frozen=True)
class Table:
    graph: object
    choices: object
    complete: bool
    attempts: int

    @property
    def menu(self):
        return tuple(c.profile.option(k) for k, c in self.choices.items())


def named(g):
    return Table(
        g,
        MappingProxyType(
            {k: Choice(p.policy, inspect(g, p.policy)) for k, p in g.programs.items()}
        ),
        False,
        0,
    )


def _insert(frontier, choice):
    if any(p.profile.dominates(choice.profile) for p in frontier):
        return
    frontier[:] = [p for p in frontier if not choice.profile.dominates(p.profile)]
    frontier.append(choice)


def combine(table, limit):
    """Merge children of each wave, retaining only nondominated complete continuations.

    Every node is a paid prefix and has a unique parent. The traversal is independent
    of insertion order (the graph may have been preseeded with many programs).
    """
    g = table.graph
    order = [g.start]
    for s in order:
        for branches in s.edges.values():
            order.extend(branches.values())
    solved = {}
    work = 0
    vectors = tuple((w.mass[0],) for w in g.worlds)
    root = []
    for p in table.choices.values():
        _insert(root, p)
    finished = True
    for s in reversed(order):
        frontier = root if s is g.start else []
        if g.stop(s):
            returned = tuple(i for _, i in gains(g, s.possible, vectors, s.frame.eligible, g.k))
            _insert(frontier, Choice(Policy(returned, {}), _leaf(g, s, returned)))
        for wave, children in s.edges.items():
            pieces = tuple(solved[t] for t in children.values())
            for cell in product(*pieces):
                if limit is not None and work >= limit:
                    finished = False
                    break
                work += 1
                policy = Policy(wave, {z: p.policy for z, p in zip(children, cell, strict=True)})
                _insert(frontier, Choice(policy, _sum(tuple(p.profile for p in cell))))
            if not finished:
                break
        solved[s] = frontier
        if not finished:
            break
    # Keep the identity of an existing baseline on equality.
    labels = {id(c): name for name, c in table.choices.items()}
    choices = {}
    for i, choice in enumerate(root):
        name = labels.get(id(choice))
        if name is None:
            name = f"combined/{i}"
            while name in table.choices or name in choices:
                name += "+"
        choices[name] = choice
    return Table(g, MappingProxyType(choices), finished and g.complete, work)
