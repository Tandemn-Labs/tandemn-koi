"""Small, data-only Python expression workspace for recursive planning.

Interpret syntax directly. Values are JSON data, commands are named broker
operations. There is no interpreter namespace, import, eval or access to a
service object from a program.
"""

import ast
import json
import math
import operator
import statistics
import time
from collections.abc import Callable

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _column(rows, key):
    return [row[key] for row in rows if row.get(key) is not None]


def _pairs(left, right, key):
    index = {r[key]: r for r in right if key in r}
    return [{"left": r, "right": index[r[key]]} for r in left if key in r and r[key] in index]


BUILTINS: dict[str, Callable] = {
    "abs": abs,
    "len": len,
    "min": min,
    "max": max,
    "sum": sum,
    "round": round,
    "mean": statistics.fmean,
    "median": statistics.median,
    "sorted": sorted,
    "column": _column,
    "join": _pairs,
    "get": lambda record, key, default=None: record.get(key, default),
}


class Workspace:
    def __init__(self, values, deadline, dispatch=None):
        self.values = values
        self.deadline = deadline
        self.dispatch = dispatch
        self.steps = 0
        self.calls = []
        self.size = 0

    def _charge(self):
        self.steps += 1
        if self.steps > 32000 or time.monotonic() >= self.deadline:
            raise ValueError("workspace operation or time limit")

    def _store(self, value):
        self.size += len(json.dumps(value, allow_nan=False, default=str))
        if self.size > 2_000_000:
            raise ValueError("workspace data limit")
        return value

    def _sequence(self, values):
        if not isinstance(values, list | tuple) or len(values) > 1024:
            raise ValueError("expected at most 1024 rows")
        return values

    def _expression(self, node):
        self._charge()
        if isinstance(node, ast.Constant) and type(node.value) in (
            str,
            int,
            float,
            bool,
            type(None),
        ):
            return node.value
        if isinstance(node, ast.Name):
            return self.values[node.id]
        if isinstance(node, ast.Subscript):
            return self._expression(node.value)[self._expression(node.slice)]
        if isinstance(node, ast.List | ast.Tuple):
            return self._store([self._expression(elt) for elt in node.elts])
        if isinstance(node, ast.Dict):
            return self._store(
                {
                    self._expression(k): self._expression(v)
                    for k, v in zip(node.keys, node.values, strict=True)
                }
            )
        if isinstance(node, ast.UnaryOp):
            value = self._expression(node.operand)
            if isinstance(node.op, ast.Not):
                return not value
            if isinstance(node.op, ast.USub) and type(value) in (float, int):
                return -value
        if isinstance(node, ast.IfExp):
            return self._expression(node.body if self._expression(node.test) else node.orelse)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(self._expression(elt) for elt in node.values)
            return any(self._expression(elt) for elt in node.values)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            return OPS[type(node.ops[0])](
                self._expression(node.left), self._expression(node.comparators[0])
            )
        if isinstance(node, ast.BinOp):
            a, b = self._expression(node.left), self._expression(node.right)
            if not all(
                type(v) in (float, int) and math.isfinite(v) and abs(v) <= 1e100 for v in (a, b)
            ):
                raise ValueError("arithmetic requires finite numbers")
            return OPS[type(node.op)](a, b)
        if isinstance(node, ast.ListComp) and len(node.generators) == 1:
            generator = node.generators[0]
            if not isinstance(generator.target, ast.Name):
                raise ValueError("use a single variable in a comprehension")
            name = generator.target.id
            items = self._sequence(self._expression(generator.iter))
            outer = self.values
            self.values = outer.copy()
            try:
                result = []
                for item in items:
                    self._charge()
                    self.values[name] = item
                    if all(self._expression(test) for test in generator.ifs):
                        result.append(self._store(self._expression(node.elt)))
                return result
            finally:
                self.values = outer
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            args = [self._expression(a) for a in node.args]
            kwargs = {k.arg: self._expression(k.value) for k in node.keywords if k.arg}
            if len(kwargs) != len(node.keywords):
                raise ValueError("expected named arguments")
            if name in BUILTINS:
                return self._store(BUILTINS[name](*args, **kwargs))
            if self.dispatch is None or args or len(self.calls) >= 16:
                raise ValueError("invalid workspace operation or call limit")
            response = self.dispatch(name, kwargs)
            self.calls.append(response)
            if response["status"] != "ok":
                raise ValueError(response["error"])
            return self._store(response["data"])
        raise ValueError(f"unsupported workspace syntax: {type(node).__name__}")

    def run(self, program):
        if not isinstance(program, str) or len(program) > 16384:
            raise ValueError("expected at most 16384 characters of workspace input")
        commands = ast.parse(program).body
        if not 1 <= len(commands) <= 64:
            raise ValueError("expected 1..64 assignments or expressions")
        result = None
        for command in commands:
            if isinstance(command, ast.Expr):
                result = self._expression(command.value)
            elif (
                isinstance(command, ast.Assign)
                and len(command.targets) == 1
                and isinstance(command.targets[0], ast.Name)
            ):
                result = self._expression(command.value)
                self.values[command.targets[0].id] = result
            else:
                raise ValueError("expected assignment or expression")
        return self._store(result)
