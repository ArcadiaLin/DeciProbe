"""Strict finite-v1 baselines. Compile only named fixed queues and a paid switch."""

from physical import count

from .plans import after, fixed, permutation, v2_queue


def _name(value):
    if type(value) is not str or not value or value != value.strip() or not value.isprintable():
        raise ValueError("use a nonempty printable name without surrounding whitespace")
    return value


def _array(value, n=None):
    if type(value) is not list or (n is not None and len(value) != n):
        raise ValueError("invalid pinned array or entry length")
    return value


def compile_pins(board, device, orders, items, vector):
    """Validate public references without generating layouts or calling admit."""
    c = board.contract
    paths = {"input": tuple(range(c.n))}
    for pair in _array(orders):
        label, ids = _array(pair, 2)
        if _name(label) in paths:
            raise ValueError("duplicate order label")
        paths[label] = permutation(c, _array(ids))
    requests = {_name(r.key): r for r in device.extra}
    tiers = frozenset(map(count, device.tiers))
    if len(requests) != len(device.extra) or len(tiers) != len(device.tiers):
        raise ValueError("duplicate extra key or tier")
    queues = {}

    def scan(pair):
        order, tier = _array(pair, 2)
        if _name(order) not in paths or count(tier) not in tiers or tier > c.ref:
            raise ValueError("unknown pinned order or tier")
        ident = (order, tier)
        if ident not in queues:
            queues[ident] = v2_queue(board, fixed(tier, paths[order]))
        return queues[ident]

    def compile_one(spec):
        request = requests.get(_name(spec["key"]))
        if request is None or request.kind not in ("view", "S4") or request.needs or request.when:
            raise ValueError("a pinned probe needs one initially public view or S4 key")
        table = {}
        for case in _array(spec["cases"]):
            raw, order, tier = _array(case, 3)
            if not _array(raw) or any(type(x) not in (str, int) for x in raw):
                raise ValueError("use a nonempty exact vector, or the separate failure branch")
            try:
                value = vector(raw)
            except ZeroDivisionError as exc:
                raise ValueError("invalid pinned fraction") from exc
            if value in table:
                raise ValueError("duplicate pinned receipt")
            table[value] = scan([order, tier])
        failed, other = scan(spec["failure"]), scan(spec["otherwise"])

        def choose(raw):
            return table.get(raw, other) if raw else failed

        return after(request.key, choose, name=spec["name"])

    programs = {}
    for spec in _array(items):
        if type(spec) is not dict or spec.keys() != {
            "name",
            "key",
            "cases",
            "failure",
            "otherwise",
        }:
            raise ValueError("expected pinned name, key, cases, failure and otherwise")
        name = _name(spec["name"])
        # Every automatically generated program name contains a slash.
        if "/" in name or name in programs:
            raise ValueError("unique pinned program names without '/' required")
        programs[name] = compile_one(spec)
    return tuple(programs.items())
