#!/usr/bin/env python3
"""Replace the Der nodes of a graph of com.yacoda.fmi-ls-onnx by their expansion:
the chain rule over the nodes that compute the argument, with the derivative of
each graph input as the specification gives it (time: 1, a parameter: 0, a
variable: the graph input that is bound to its derivative).

Usage: expand_der.py fmu-folder output.onnx

Limits: the argument of a Der is differentiated through the core operators
except ReduceProd, ReduceMin and ReduceMax, and through local functions made of
these, Atan2 and Interp1 among them, which are replaced by their bodies; not
through If, Loop and Scan. Max, Min and Abs get the derivative of the operand that is
selected (the first one where two are equal). Needs the Python package onnx.
"""
import copy
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import onnx
import onnx.inliner
from onnx import helper, numpy_helper
import numpy as np

LS_DOMAIN = "com.yacoda.fmi-ls-onnx"

# The same operator on the derivative of the first input
LINEAR = {"Identity", "Reshape", "Expand", "Squeeze", "Unsqueeze", "Slice", "Gather", "GatherND",
          "Tile", "Transpose", "ReduceSum", "Trilu", "Neg"}
# The derivative is zero
CONSTANT = {"Sign", "Floor", "Ceil", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Equal",
            "And", "Or", "Not", "Cast", "Shape", "Range", "Constant", "EyeLike"}


class DerError(Exception):
    """A Der node that cannot be expanded."""


def has_der(model):
    return any(n.domain == LS_DOMAIN and n.op_type == "Der" for n in model.graph.node)


def expand_der(model, derivatives):
    """A copy of the model without Der nodes.

    derivatives: for each graph input, the name of the graph input that is its
    time derivative, 1.0 for the time input, 0.0 for a parameter, or None if it
    has no derivative.
    """
    # through the local functions: their bodies, in place of the calls
    model = onnx.inliner.inline_local_functions(model) if model.functions \
        else copy.deepcopy(model)
    graph = model.graph
    nodes = list(graph.node)
    del graph.node[:]
    out = graph.node
    constants = {i.name for i in graph.initializer}
    producer = {}
    tangent = {}  # tensor name -> name of its derivative, None for zero
    counter = [0]

    def emit(op_type, inputs, **attributes):
        counter[0] += 1
        name = f"__der_{counter[0]}"
        node = helper.make_node(op_type, inputs, [name], **attributes)
        out.append(node)
        producer[name] = node
        return name

    def number(value):
        return emit("Constant", [], value=numpy_helper.from_array(np.array(value, np.float64)))

    def zeros_like(x):
        return emit("Expand", [number(0.0), emit("Shape", [x])])

    def fit(t, like):
        """The derivative t, or zero, with the shape of the tensor 'like'."""
        return zeros_like(like) if t is None else emit("Expand", [t, emit("Shape", [like])])

    def add(a, b):
        if a is None or b is None:
            return b if a is None else a
        return emit("Add", [a, b])

    def scaled(t, factor):
        return None if t is None else emit("Mul", [t, factor])

    def same_node(node, first):
        clone = copy.deepcopy(node)
        counter[0] += 1
        name = f"__der_{counter[0]}"
        clone.name = ""
        clone.input[0] = first
        del clone.output[:]
        clone.output.append(name)
        out.append(clone)
        producer[name] = clone
        return name

    def selected(node, greater):
        """Max or Min of any number of inputs: the derivative of the selected input."""
        value, t = node.input[0], tan(node.input[0])
        for x in node.input[1:]:
            tx = tan(x)
            both = emit(node.op_type, [value, x])
            if t is not None or tx is not None:
                first = emit("GreaterOrEqual" if greater else "LessOrEqual", [value, x])
                t = emit("Where", [first, fit(t, both), fit(tx, both)])
            value = both
        return t

    def tan(name):
        if name in tangent:
            return tangent[name]
        if name in constants:
            result = None
        elif name not in producer:
            if name not in derivatives:
                raise DerError(f"'{name}' is not a tensor of the graph")
            d = derivatives[name]
            if d is None:
                raise DerError(f"the argument depends on '{name}', which has no derivative")
            result = None if d == 0.0 else number(1.0) if d == 1.0 else d
        else:
            result = rule(producer[name])
        tangent[name] = result
        return result

    def rule(node):
        op, x, y = node.op_type, list(node.input), node.output[0]
        if node.domain not in ("", "ai.onnx"):
            raise DerError(f"cannot differentiate through {node.domain}.{op}")
        if op in CONSTANT:
            return None
        if op in LINEAR:
            t = tan(x[0])
            return None if t is None else same_node(node, t)
        if op == "Concat":
            ts = [tan(i) for i in x]
            if all(t is None for t in ts):
                return None
            return emit("Concat", [fit(t, i) for t, i in zip(ts, x)],
                        axis=helper.get_node_attr_value(node, "axis"))
        if op == "ScatterND":
            ts = [tan(x[0]), tan(x[2])]
            if all(t is None for t in ts):
                return None
            clone = same_node(node, fit(ts[0], x[0]))
            producer[clone].input[2] = fit(ts[1], x[2])
            # the inputs of the clone come before it
            out.remove(producer[clone])
            out.append(producer[clone])
            return clone
        if op in ("Add", "Sub"):
            ta, tb = tan(x[0]), tan(x[1])
            if op == "Sub" and tb is not None:
                tb = emit("Neg", [tb])
            t = add(ta, tb)
            return None if t is None else fit(t, y)
        if op == "Mul":
            t = add(scaled(tan(x[0]), x[1]), scaled(tan(x[1]), x[0]))
            return None if t is None else fit(t, y)
        if op == "Div":
            ta, tb = tan(x[0]), tan(x[1])
            if tb is not None:
                tb = emit("Neg", [emit("Mul", [tb, y])])
            t = add(ta, tb)
            return None if t is None else emit("Div", [fit(t, y), x[1]])
        if op == "MatMul":
            ta, tb = tan(x[0]), tan(x[1])
            return add(None if ta is None else emit("MatMul", [ta, x[1]]),
                       None if tb is None else emit("MatMul", [x[0], tb]))
        if op == "Pow":
            ta, tb = tan(x[0]), tan(x[1])
            t = None
            if ta is not None:
                lower = emit("Pow", [x[0], emit("Sub", [x[1], number(1.0)])])
                t = emit("Mul", [ta, emit("Mul", [x[1], lower])])
            if tb is not None:
                t = add(t, emit("Mul", [tb, emit("Mul", [y, emit("Log", [x[0]])])]))
            return None if t is None else fit(t, y)
        if op == "Where":
            ta, tb = tan(x[1]), tan(x[2])
            if ta is None and tb is None:
                return None
            return emit("Where", [x[0], fit(ta, y), fit(tb, y)])
        if op in ("Max", "Min"):
            return selected(node, op == "Max")
        unary = {
            "Sin": lambda: emit("Cos", x),
            "Cos": lambda: emit("Neg", [emit("Sin", x)]),
            "Tan": lambda: emit("Add", [number(1.0), emit("Mul", [y, y])]),
            "Asin": lambda: emit("Div", [number(1.0), emit("Sqrt", [emit("Sub", [
                number(1.0), emit("Mul", [x[0], x[0]])])])]),
            "Acos": lambda: emit("Div", [number(-1.0), emit("Sqrt", [emit("Sub", [
                number(1.0), emit("Mul", [x[0], x[0]])])])]),
            "Atan": lambda: emit("Div", [number(1.0), emit("Add", [
                number(1.0), emit("Mul", [x[0], x[0]])])]),
            "Sinh": lambda: emit("Cosh", x),
            "Cosh": lambda: emit("Sinh", x),
            "Tanh": lambda: emit("Sub", [number(1.0), emit("Mul", [y, y])]),
            "Exp": lambda: y,
            "Log": lambda: emit("Div", [number(1.0), x[0]]),
            "Sqrt": lambda: emit("Div", [number(0.5), y]),
            "Abs": lambda: emit("Sign", x),
        }
        if op in unary:
            t = tan(x[0])
            return None if t is None else emit("Mul", [t, unary[op]()])
        # anything else: only if nothing in it varies with time
        inner = [i for i in x if i]
        for attribute in node.attribute:
            if attribute.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS):
                raise DerError(f"cannot differentiate through {op}")
        if all(tan(i) is None for i in inner):
            return None
        raise DerError(f"cannot differentiate through {op}")

    for node in nodes:
        if node.domain == LS_DOMAIN and node.op_type == "Der":
            t = tan(node.input[0])
            name = zeros_like(node.input[0]) if t is None else t
            node = helper.make_node("Identity", [name], list(node.output))
        out.append(node)
        for o in node.output:
            producer[o] = node
    for i in reversed(range(len(model.opset_import))):
        if model.opset_import[i].domain == LS_DOMAIN:
            del model.opset_import[i]
    del graph.value_info[:]
    return model


def derivatives_of(folder, ls_dir):
    """The derivatives of the graph inputs that the manifest and the model description give."""
    from check_ls_onnx import read_manifest, read_variables
    errors = []
    variables = read_variables(ET.parse(Path(folder) / "modelDescription.xml").getroot(), errors)
    binding = read_manifest(ET.parse(Path(folder) / ls_dir / "fmi-ls-manifest.xml").getroot(),
                            errors)
    return binding.derivatives(variables)


if __name__ == "__main__":
    from check_ls_onnx import LS_DIR
    folder, target = sys.argv[1:]
    model = onnx.load(str(Path(folder) / LS_DIR / "model.onnx"))
    onnx.save(expand_der(model, derivatives_of(folder, LS_DIR)), target)
