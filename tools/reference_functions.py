#!/usr/bin/env python3
"""The operators Atan2 and Interp1 of com.yacoda.fmi-ls-onnx: their reference
bodies (functions/*.onnxtxt) as ONNX local functions, their definition in numpy,
and a comparison of a function of a model with the definition.

Usage: reference_functions.py     compare the reference bodies with the definition
"""
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnx.reference
from onnx import TensorProto, helper

LS_DOMAIN = "com.yacoda.fmi-ls-onnx"
FUNCTIONS = Path(__file__).resolve().parent.parent / "functions"
# name -> (number of inputs, attributes)
SIGNATURES = {"Atan2": (2, []), "Interp1": (3, ["interpolation", "extrapolation"])}
INTERPOLATIONS = {0: "linear", 1: "constant"}
EXTRAPOLATIONS = {0: "hold", 1: "linear", 2: "periodic"}


def reference_function(name):
    """The reference body of Atan2 or Interp1 as a FunctionProto."""
    return onnx.parser.parse_function((FUNCTIONS / f"{name}.onnxtxt").read_text())


def interp1_scalar(x, b, v, interpolation, extrapolation):
    """The definition of Interp1 for one number x."""
    n = len(b)
    if math.isnan(x):
        return math.nan
    if x < b[0] or x > b[-1]:
        if extrapolation == 2:
            if math.isinf(x):
                return math.nan
            period = b[-1] - b[0]
            x = x - period * math.floor((x - b[0]) / period)
            x = min(max(x, b[0]), b[-1])
        elif extrapolation == 0 or interpolation == 1:
            return v[0] if x < b[0] else v[-1]
        else:
            i = 0 if x < b[0] else n - 2
            with np.errstate(invalid="ignore"):
                return v[i] + (v[i + 1] - v[i]) * ((x - b[i]) / (b[i + 1] - b[i]))
    if x == b[-1]:
        return v[-1]
    i = max(j for j in range(n - 1) if b[j] <= x)
    if interpolation == 1:
        return v[i]
    return v[i] + (v[i + 1] - v[i]) * ((x - b[i]) / (b[i + 1] - b[i]))


def interp1(x, breakpoints, values, interpolation, extrapolation):
    """The definition of Interp1."""
    b, v = np.asarray(breakpoints, np.float64), np.asarray(values, np.float64)
    x = np.asarray(x, np.float64)
    result = [interp1_scalar(e, b, v, interpolation, extrapolation) for e in x.reshape(-1)]
    return np.array(result, np.float64).reshape(x.shape)


def table_problems(breakpoints, values, interpolation, extrapolation):
    """What is wrong with a table of Interp1, as a list of texts."""
    b, v = np.asarray(breakpoints), np.asarray(values)
    problems = []
    if b.ndim != 1 or v.shape != b.shape or b.size < 2:
        return [f"breakpoints of shape {list(b.shape)} and values of shape {list(v.shape)}: "
                "expected two vectors of the same length, at least 2"]
    if (np.diff(b) < 0).any() or not b[0] < b[-1]:
        problems.append("the breakpoints do not increase")
    elif interpolation == 0 and extrapolation == 1 and not (b[0] < b[1] and b[-2] < b[-1]):
        problems.append("linear extrapolation from an end segment without width")
    return problems


INF, NAN = math.inf, math.nan
ATAN2_POINTS = [
    (1.0, 2.0), (1.0, -2.0), (-1.0, 2.0), (-1.0, -2.0), (0.3, 0.0), (-0.3, 0.0), (0.3, -0.0),
    (0.0, 0.0), (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0), (0.0, 1.5), (-0.0, 1.5), (0.0, -1.5),
    (-0.0, -1.5), (INF, INF), (INF, -INF), (-INF, INF), (-INF, -INF), (INF, 1.0), (-INF, -1.0),
    (2.0, INF), (-2.0, INF), (2.0, -INF), (-2.0, -INF), (NAN, 1.0), (1.0, NAN), (1e-300, 1e300),
    (1e300, 1e-300), (-3.7, 0.001),
]
INTERP1_X = [-INF, -7.25, -2.5, -1.0, -0.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.999, 3.0, 3.5, 7.25,
             11.0, INF, NAN]
# (breakpoints, values, can be used with linear extrapolation)
INTERP1_TABLES = [
    ([0.0, 1.0, 1.0, 3.0], [0.5, 1.0, 2.0, -2.5], True),     # a jump at 1
    ([0.0, 0.5, 2.0, 2.5, 3.0], [1.0, 3.0, 2.0, 2.0, 1.0], True),
    ([0.0, 0.0, 2.0, 3.0, 3.0], [5.0, 1.0, 3.0, 4.0, 7.0], False),  # jumps at both ends
    ([-1.0, 2.0], [4.0, -2.0], True),
]


def same(a, b):
    """Equal up to rounding, with the same NaN, infinities and signs of zeros."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return (a.shape == b.shape and np.allclose(a, b, rtol=1e-13, atol=0.0, equal_nan=True)
            and np.array_equal(np.signbit(a) | np.isnan(a), np.signbit(b) | np.isnan(b)))


def function_problems(function):
    """Compare a local function Atan2 or Interp1 of a model with the definition of the
    operator, at points that cover the special cases. Returns a list of texts."""
    name = function.name
    n_inputs, attributes = SIGNATURES[name]
    problems = []
    if len(function.input) != n_inputs or len(function.output) != 1:
        return [f"function {name} has {len(function.input)} inputs and "
                f"{len(function.output)} outputs"]
    if sorted(function.attribute) != sorted(attributes) or function.attribute_proto:
        return [f"function {name} has the attributes "
                f"{sorted(function.attribute) + [a.name for a in function.attribute_proto]}, "
                f"expected {sorted(attributes)} without defaults"]

    def run(inputs, **given):
        names = [f"in{k}" for k in range(n_inputs)]
        graph = helper.make_graph(
            [helper.make_node(name, names, ["out"], domain=LS_DOMAIN, **given)], "test",
            [helper.make_tensor_value_info(n, TensorProto.DOUBLE, None) for n in names],
            [helper.make_tensor_value_info("out", TensorProto.DOUBLE, None)])
        model = helper.make_model(graph, functions=[function], ir_version=8, opset_imports=[
            helper.make_opsetid("", 18), helper.make_opsetid(LS_DOMAIN, 1)])
        feeds = {n: np.asarray(a, np.float64) for n, a in zip(names, inputs)}
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            return onnx.reference.ReferenceEvaluator(model).run(None, feeds)[0]

    try:
        if name == "Atan2":
            y, x = (np.array(c) for c in zip(*ATAN2_POINTS))
            got, want = run([y, x]), np.arctan2(y, x)
            for k in np.flatnonzero([not same(g, w) for g, w in zip(got, want)]):
                problems.append(f"function Atan2: {got[k]!r} for ({y[k]!r}, {x[k]!r}), "
                                f"expected {want[k]!r}")
            # broadcasting, and the shape of the result
            grid = run([y.reshape(-1, 1), x[:4]])
            if not same(grid, np.arctan2(y.reshape(-1, 1), x[:4])):
                problems.append("function Atan2 does not broadcast")
        else:
            x = np.array(INTERP1_X)
            for b, v, linear_ends in INTERP1_TABLES:
                for interpolation in INTERPOLATIONS:
                    for extrapolation in EXTRAPOLATIONS:
                        if interpolation == 0 and extrapolation == 1 and not linear_ends:
                            continue
                        got = run([x, b, v], interpolation=interpolation,
                                  extrapolation=extrapolation)
                        with np.errstate(all="ignore"):
                            want = interp1(x, b, v, interpolation, extrapolation)
                        for k in np.flatnonzero([not same(g, w) for g, w in zip(got, want)]):
                            problems.append(
                                f"function Interp1 ({INTERPOLATIONS[interpolation]}, "
                                f"{EXTRAPOLATIONS[extrapolation]}), breakpoints {b}, values {v}: "
                                f"{got[k]!r} at {x[k]!r}, expected {want[k]!r}")
            b, v, _ = INTERP1_TABLES[0]
            grid = run([x.reshape(2, 9), b, v], interpolation=0, extrapolation=0)
            if grid.shape != (2, 9):
                problems.append("function Interp1: the result has not the shape of x")
    except Exception as e:  # the reference implementation raises several types
        problems.append(f"function {name} cannot be evaluated: {type(e).__name__}: {e}")
    return problems[:10]


if __name__ == "__main__":
    found = [p for name in SIGNATURES for p in function_problems(reference_function(name))]
    for p in found:
        print(p)
    print("FAILED" if found else "OK")
    sys.exit(1 if found else 0)
