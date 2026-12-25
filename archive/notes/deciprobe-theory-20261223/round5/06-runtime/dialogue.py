"""One line per request or receipt. Planning is finished before this module is called."""

import json
from secrets import randbelow as private_draw

from physical import Bill, Feedback

from . import blindfold, issuance
from .contract import State
from .explain import ledger, plain, trace
from .running import Receipt
from .wire import bill, fields, vector


def _receipt(text):
    """Preserve independent charge fields when another field is ill-typed.

    Invalid JSON numbers and duplicate keys become a sentinel, never a legal
    read (including the explicit empty-vector or null failure encodings).
    Malformed framing leaves the whole receipt unverified.
    """
    invalid = object()

    def integer(raw):
        try:
            return int(raw)
        except ValueError:
            return invalid

    def unique(pairs):
        result = {}
        for key, value in pairs:
            result[key] = invalid if key in result else value
        return result

    return json.loads(
        text,
        object_pairs_hook=unique,
        parse_int=integer,
        parse_float=lambda raw: invalid,
        parse_constant=lambda raw: invalid,
    )


def _encode(obj):
    return json.dumps(
        plain(obj), ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def emit(send, kind, fields):
    send(_encode({kind: fields}))


def run(report, receive, send, *, draw=private_draw, compact=False, inspection=None):
    """Execute one authorized wire task. Each callback sees the current ticket only."""
    if not report.ready:
        raise ValueError("no executable decision")
    if inspection is not None and inspection.decision is not report.result:
        raise ValueError("diagnostic scope differs from the dispatched decision")
    draws = []

    def toss(n):
        pick = draw(n)
        draws.append((n, pick))
        return pick

    def exchange(tag, request, required):
        emit(send, tag, request)
        obj = {}
        try:
            line = receive()
        except (ValueError, KeyError, TypeError, EOFError, StopIteration, OSError, RecursionError):
            return {}, False
        try:
            parsed = _receipt(line)
            if type(parsed) is not dict:
                return {}, False
            obj = parsed
            valid = _encode(obj.get("ticket")) == _encode(request)
            fields(obj, "ticket " + required)
        except (ValueError, KeyError, TypeError, OSError, RecursionError):
            return obj, False
        return obj, valid

    def observe(t):
        if isinstance(t, blindfold.Ticket):
            req = {
                "scope": t.scope,
                "protocol": report.protocol,
                "turn": t.turn,
                "ids": t.ids,
                "fee": t.fee,
            }
            obj, ok = exchange("dispatch", req, "bits fee")
            bits = obj.get("bits")
            return blindfold.Receipt(
                t if ok else None, tuple(bits) if type(bits) is list else None, obj.get("fee")
            )

        if report.method in ("serial", "linked"):
            req = {
                "scope": t.scope,
                "protocol": t.protocol,
                "version": t.version,
                "turn": t.turn,
                "stage": t.stage,
                "local_scope": t.local_scope,
                "local_turn": t.local_turn,
                "offset": t.offset,
                "keys": t.wave.keys,
                "gates": tuple((g.cut, g.witness) for g in t.wave.gates),
                "members": tuple(tuple(t.offset + i for i in r.ids) for r in t.requests),
                "bill": t.due,
            }
            return settle(t, req)
        board = report.board
        fees = board.price(State(), t.requests)  # finite-v1 exact tariff ignores paid values
        due = dict.fromkeys(Bill._fields, 0)
        for r, v in zip(t.requests, fees, strict=True):
            due[r.account] += v
        req = {
            "scope": t.scope,
            "protocol": t.protocol,
            "version": t.version,
            "turn": t.turn,
            "keys": t.wave.keys,
            "gates": tuple((g.cut, g.witness) for g in t.wave.gates),
            "members": tuple(r.ids for r in t.requests),
            "bill": due,
        }
        return settle(t, req)

    def settle(t, req):
        obj, ok = exchange("dispatch", req, "reads bill")
        try:
            cost = bill(obj.get("bill"))
        except (TypeError, ValueError):
            cost = None
        reads = obj.get("reads")
        try:
            raw = tuple(vector(v) for v in reads) if type(reads) is list else ()
        except (TypeError, ValueError, ZeroDivisionError):
            raw = ()
        return Receipt(t if ok else None, Feedback(raw, cost))

    def review(t):
        req = {
            "scope": t.scope,
            "protocol": t.protocol,
            "version": t.version,
            "turn": t.turn,
            "key": t.request.key,
            "ids": t.request.ids,
            "inside": t.inside,
            "fee": t.reserve,
            "frozen": t.frozen.returned,
        }
        obj, ok = exchange("audit", req, "bit fee")
        return issuance.AuditReceipt(t if ok else None, obj.get("bit"), obj.get("fee"))

    options = {} if report.method == "reference" else {"randbelow": toss}
    if report.method == "issuance":
        options["review"] = review
    if report.can_stream:
        result = report.execute_static(observe, **options, compact=compact)
    elif compact:
        raise ValueError("compact trace requires a verified fixed-table schedule")
    else:
        result = report.execute(observe, **options)
    try:
        data = trace(report, result)
        if inspection is not None:
            inspection.execution(data, result)
        line = _encode({"execution": dict(data, draws=draws)})
    except (ArithmeticError, ValueError, KeyError, TypeError, RecursionError) as error:
        data = ledger(report, result)
        line = _encode(
            {"execution": dict(data, draws=draws, diagnostic_error=type(error).__name__)}
        )
    send(line)
    return result
