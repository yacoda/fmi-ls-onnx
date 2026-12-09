#!/usr/bin/env python3
"""Check an FMU, or an unpacked FMU folder, against the layered standard
com.yacoda.fmi-ls-onnx (docs/index.adoc).

Usage: check_ls_onnx.py [--names-only] [--no-evaluation] fmu-or-folder...

  --names-only     the folder is in the legacy form, the directory
                   extra/org.lacemodelica.ls-onnx-serialization with a
                   manifest without content: derive the binding from the
                   tensor names (appendix A of the specification) and check
                   the rest
  --no-evaluation  do not evaluate the graph

Exit status 1 if a rule is violated. Needs the Python packages onnx and numpy.
"""
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnx.reference

LS_NAME = "com.yacoda.fmi-ls-onnx"
LS_VERSION = "0.1"
LS_DIR = "extra/" + LS_NAME
LEGACY_NAME = "org.lacemodelica.ls-onnx-serialization"
LEGACY_DIR = "extra/" + LEGACY_NAME
LS_NAMESPACE = "{http://fmi-standard.org/fmi-ls-manifest}"
OPSET = 18
MIN_IR_VERSION = 8

DOUBLE, BOOL, INT64 = onnx.TensorProto.DOUBLE, onnx.TensorProto.BOOL, onnx.TensorProto.INT64
FLOAT_TYPES = {"Float32", "Float64"}
INTEGER_TYPES = {"Int8", "UInt8", "Int16", "UInt16", "Int32", "UInt32", "Int64", "UInt64",
                 "Enumeration"}
PARAMETER_CAUSALITIES = {"parameter", "calculatedParameter", "structuralParameter"}

CORE_OPERATORS = set("""
    Abs Acos Add Asin Atan Ceil Cos Cosh Div Exp Floor Log Max Min Mul Neg Pow Sign Sin Sinh
    Sqrt Sub Tan Tanh
    And Cast Equal Greater GreaterOrEqual Less LessOrEqual Not Or Where
    Concat Constant Expand EyeLike Gather GatherND Identity Range Reshape ScatterND Shape
    Slice Squeeze Tile Transpose Trilu Unsqueeze
    MatMul ReduceMax ReduceMin ReduceProd ReduceSum
""".split())
CONTROL_FLOW_OPERATORS = {"If", "Loop", "Scan"}

ATTRIBUTES = ("Start", "Min", "Max", "Nominal")
INPUT_ELEMENTS = {"Time": {"tensor"}, "Variable": {"tensor", "valueReference"},
                  "Delay": {"tensor", "expression", "delayTime"}}
OUTPUT_ELEMENTS = {"Residual": {"tensor"}, "InitialResidual": {"tensor"},
                   "Assertion": {"tensor", "level", "message"},
                   **{a: {"tensor", "valueReference"} for a in ATTRIBUTES}}
OPTIONAL_ATTRIBUTES = {"level", "message"}


# The model description

class Variable:
    def __init__(self, element, variables_by_vr=None):
        self.element = element
        self.type = element.tag
        self.name = element.get("name")
        self.vr = element.get("valueReference")
        self.causality = element.get("causality", "local")
        self.variability = element.get(
            "variability", "continuous" if self.type in FLOAT_TYPES else "discrete")
        self.initial = element.get("initial")
        self.derivative = element.get("derivative")

    def shape(self, variables):
        """The dimensions, None if one is not a number."""
        shape = []
        for d in self.element.findall("Dimension"):
            start = d.get("start")
            if start is None:
                size = variables.get(d.get("valueReference"))
                start = size.element.get("start") if size is not None else None
            if start is None or not start.isdigit():
                return None
            shape.append(int(start))
        return tuple(shape)

    def is_parameter(self):
        return self.causality in PARAMETER_CAUSALITIES or self.variability == "constant"

    def start(self, variables):
        """The literal start value as an array of the shape of the variable, or None."""
        text = self.element.get("start")
        shape = self.shape(variables)
        if text is None or shape is None:
            return None
        try:
            if self.type == "Boolean":
                values = [{"true": True, "false": False}[t] for t in text.split()]
            else:
                values = [float(t) for t in text.split()]
        except (KeyError, ValueError):
            return None
        n = int(np.prod(shape))
        if len(values) == 1 and n != 1:
            values = values * n
        if len(values) != n:
            return None
        return np.array(values, dtype=bool if self.type == "Boolean" else np.float64).reshape(shape)

    def elem_type(self):
        if self.type == "Boolean":
            return BOOL
        if self.type in FLOAT_TYPES or self.type in INTEGER_TYPES:
            return DOUBLE
        return None


def read_variables(model_description, errors):
    variables = {}
    for e in model_description.find("ModelVariables"):
        v = Variable(e)
        if v.vr in variables:
            errors.append(f"modelDescription.xml: value reference {v.vr} is used twice")
        variables[v.vr] = v
    return variables


# The graph

def tensor_shape(value_info):
    """The static shape of a graph input or output, None if it is not static."""
    t = value_info.type.tensor_type
    if not t.HasField("shape"):
        return None
    if any(not d.HasField("dim_value") for d in t.shape.dim):
        return None
    return tuple(d.dim_value for d in t.shape.dim)


def subgraphs(node):
    for a in node.attribute:
        if a.type == onnx.AttributeProto.GRAPH:
            yield a.g
        elif a.type == onnx.AttributeProto.GRAPHS:
            yield from a.graphs


def all_nodes(nodes):
    """The nodes, with those of their subgraphs."""
    for n in nodes:
        yield n
        for g in subgraphs(n):
            yield from all_nodes(g.node)


def check_graph(model, errors):
    """The rules on the ONNX model that do not involve the model description."""
    try:
        onnx.checker.check_model(model, full_check=True)
    except Exception as e:  # onnx raises several types
        errors.append(f"model.onnx: not a valid ONNX model: {e}")
    if model.ir_version < MIN_IR_VERSION:
        errors.append(f"model.onnx: IR version {model.ir_version}, at least {MIN_IR_VERSION} "
                      "is required")
    opsets = {o.domain: o.version for o in model.opset_import}
    if opsets.get("", opsets.get("ai.onnx")) != OPSET:
        errors.append(f"model.onnx: operator set {opsets.get('')} of the default domain, "
                      f"{OPSET} is required")
    if model.training_info:
        errors.append("model.onnx: has training information")

    graph = model.graph
    functions = {(f.domain, f.name): f for f in model.functions}
    for f in model.functions:
        if f.domain == "" or f.domain.startswith("ai.onnx"):
            errors.append(f"model.onnx: function {f.name} is in the reserved domain '{f.domain}'")
        if {o.domain: o.version for o in f.opset_import}.get("") != OPSET:
            errors.append(f"model.onnx: function {f.name} does not import operator set {OPSET} "
                          "of the default domain")

    def check_nodes(nodes, where, stack):
        for n in all_nodes(nodes):
            if n.domain in ("", "ai.onnx"):
                if n.op_type not in CORE_OPERATORS | CONTROL_FLOW_OPERATORS:
                    errors.append(f"model.onnx: operator {n.op_type} {where} is not allowed")
                for a in n.attribute:
                    if a.type in (onnx.AttributeProto.SPARSE_TENSOR,
                                  onnx.AttributeProto.SPARSE_TENSORS):
                        errors.append(f"model.onnx: sparse tensor in {n.op_type} {where}")
                    if a.type == onnx.AttributeProto.TENSOR:
                        check_tensor(a.t, f"constant of {n.op_type} {where}", errors)
                if n.op_type == "Cast":
                    to = next(a.i for a in n.attribute if a.name == "to")
                    if to not in (DOUBLE, BOOL, INT64):
                        errors.append(f"model.onnx: Cast {where} to data type "
                                      f"{onnx.TensorProto.DataType.Name(to)}")
            else:
                key = (n.domain, n.op_type)
                if key not in functions:
                    errors.append(f"model.onnx: node {n.domain}.{n.op_type} {where} is not a "
                                  "function of the model")
                elif key in stack:
                    errors.append(f"model.onnx: function {n.domain}.{n.op_type} is recursive")
                elif key not in checked:
                    checked.add(key)
                    check_nodes(functions[key].node, f"in function {n.op_type}", stack + [key])

    checked = set()
    check_nodes(graph.node, "in the graph", [])
    for key, f in functions.items():
        if key not in checked:
            checked.add(key)
            check_nodes(f.node, f"in function {f.name}", [key])

    initializers = {i.name for i in graph.initializer}
    for i in graph.initializer:
        check_tensor(i, f"initializer {i.name}", errors)
    if graph.sparse_initializer:
        errors.append("model.onnx: has sparse initializers")
    names = set()
    for kind, values in (("input", graph.input), ("output", graph.output)):
        for v in values:
            where = f"model.onnx: graph {kind} '{v.name}'"
            if v.name in names:
                errors.append(f"{where} is listed twice")
            names.add(v.name)
            if not v.type.HasField("tensor_type"):
                errors.append(f"{where} is not a tensor")
                continue
            if v.type.tensor_type.elem_type not in (DOUBLE, BOOL):
                errors.append(f"{where} has data type "
                              f"{onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type)}, "
                              "only DOUBLE and BOOL are allowed")
            if tensor_shape(v) is None:
                errors.append(f"{where} has no static shape")
            if kind == "input" and v.name in initializers:
                errors.append(f"{where} has an initializer")


def check_tensor(tensor, where, errors):
    if tensor.data_type not in (DOUBLE, BOOL, INT64):
        errors.append(f"model.onnx: {where} has data type "
                      f"{onnx.TensorProto.DataType.Name(tensor.data_type)}, only DOUBLE, BOOL "
                      "and INT64 are allowed")
    elif tensor.data_location == onnx.TensorProto.EXTERNAL:
        errors.append(f"model.onnx: {where} is stored outside the file")
    elif tensor.data_type == DOUBLE and np.isnan(onnx.numpy_helper.to_array(tensor)).any():
        errors.append(f"model.onnx: {where} contains NaN")


def dependencies(graph):
    """For each tensor of the graph, the set of graph inputs it depends on."""
    deps = {i.name: {i.name} for i in graph.input}

    def used(nodes):
        for n in nodes:
            yield from n.input
            for g in subgraphs(n):
                yield from used(g.node)

    for n in graph.node:
        d = set()
        for name in used([n]):
            d |= deps.get(name, set())
        for o in n.output:
            deps[o] = d
    return deps


# The manifest

class Binding:
    """What the manifest says about the graph inputs and outputs."""

    def __init__(self):
        self.inputs = []   # (element name, attributes)
        self.outputs = []


def read_manifest(manifest, errors, legacy=False):
    """The binding of the manifest, None if it has no <Inputs> and <Outputs>."""
    where = "fmi-ls-manifest.xml"
    if manifest.tag != "fmiLayeredStandardManifest":
        errors.append(f"{where}: the root element is <{manifest.tag}>, expected "
                      "<fmiLayeredStandardManifest>")
    name = manifest.get(LS_NAMESPACE + "fmi-ls-name")
    expected = LEGACY_NAME if legacy else LS_NAME
    if name != expected:
        errors.append(f"{where}: fmi-ls-name is '{name}', expected '{expected}'")
    version = manifest.get(LS_NAMESPACE + "fmi-ls-version", "")
    if not re.fullmatch(r"\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?", version):
        errors.append(f"{where}: fmi-ls-version '{version}' is not a semantic version")
    elif not legacy and not version.startswith(LS_VERSION + "."):
        errors.append(f"{where}: fmi-ls-version '{version}', this checker knows version "
                      f"{LS_VERSION}")
    if manifest.get(LS_NAMESPACE + "fmi-ls-description") is None:
        errors.append(f"{where}: fmi-ls-description is missing")

    children = [c.tag for c in manifest]
    if children == []:
        return None
    if children != ["Inputs", "Outputs"]:
        errors.append(f"{where}: the content is {children}, expected <Inputs> then <Outputs>")
    binding = Binding()
    for parent, allowed, entries in (("Inputs", INPUT_ELEMENTS, binding.inputs),
                                     ("Outputs", OUTPUT_ELEMENTS, binding.outputs)):
        for e in manifest.findall(parent + "/*"):
            if e.tag not in allowed:
                errors.append(f"{where}: unknown element <{e.tag}> in <{parent}>")
                continue
            given = set(e.attrib)
            missing = allowed[e.tag] - OPTIONAL_ATTRIBUTES - given
            if missing or given - allowed[e.tag]:
                errors.append(f"{where}: <{e.tag}> has the attributes {sorted(given)}, expected "
                              f"{sorted(allowed[e.tag])}")
                if missing:
                    continue
            if e.tag == "Assertion" and e.get("level", "error") not in ("error", "warning"):
                errors.append(f"{where}: <Assertion> has the level '{e.get('level')}'")
            entries.append((e.tag, dict(e.attrib)))
    return binding


def binding_from_names(graph, variables, errors):
    """The binding that the tensor names give (appendix A of the specification)."""
    by_name = {v.name: v for v in variables.values()}
    binding = Binding()
    outputs = [o.name for o in graph.output]
    input_names = [i.name for i in graph.input]
    for name in input_names:
        if re.fullmatch(r"__delay_\d+", name):
            n = name[len("__delay_"):]
            entry = ("Delay", {"tensor": name, "expression": f"delay_expr[{n}]",
                               "delayTime": f"delay_time[{n}]"})
        elif name in by_name and by_name[name].causality != "independent":
            entry = ("Variable", {"tensor": name, "valueReference": by_name[name].vr})
        elif name == "time":
            entry = ("Time", {"tensor": name})
        else:
            errors.append(f"model.onnx: graph input '{name}' is not the name of a variable")
            continue
        binding.inputs.append(entry)
    elements = {"eq": "Residual", "init_eq": "InitialResidual", "assert": "Assertion",
                "start": "Start", "min": "Min", "max": "Max", "nominal": "Nominal"}
    for name in outputs:
        m = re.fullmatch(r"([a-z_]+)\[(\d+)\]", name)
        if m and m.group(1) in ("delay_expr", "delay_time"):
            continue
        if not m or m.group(1) not in elements:
            errors.append(f"model.onnx: the name of graph output '{name}' has no meaning")
            continue
        element, n = elements[m.group(1)], int(m.group(2))
        if element not in ATTRIBUTES:
            binding.outputs.append((element, {"tensor": name}))
        elif n >= len(input_names) or input_names[n] not in by_name:
            errors.append(f"model.onnx: graph output '{name}': graph input {n} is not a variable")
        else:
            binding.outputs.append((element, {"tensor": name,
                                              "valueReference": by_name[input_names[n]].vr}))
    return binding


def write_manifest(binding, version):
    """The text of a manifest with the given binding."""
    def escape(s):
        return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                .replace('"', "&quot;"))

    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             "<fmiLayeredStandardManifest",
             '    xmlns:fmi-ls="http://fmi-standard.org/fmi-ls-manifest"',
             f'    fmi-ls:fmi-ls-name="{LS_NAME}"',
             f'    fmi-ls:fmi-ls-version="{version}"',
             '    fmi-ls:fmi-ls-description="Layered standard for ONNX-serialized symbolic '
             'expressions in FMU">']
    for parent, entries in (("Inputs", binding.inputs), ("Outputs", binding.outputs)):
        lines.append(f"    <{parent}>")
        for element, attributes in entries:
            text = " ".join(f'{k}="{escape(v)}"' for k, v in attributes.items())
            lines.append(f"        <{element} {text}/>")
        lines.append(f"    </{parent}>")
    lines.append("</fmiLayeredStandardManifest>")
    return "\n".join(lines) + "\n"


# The rules that tie the manifest, the graph and the model description together

def check_binding(binding, graph, variables, errors, warnings):
    """Returns the roles: tensor name -> (element name, variable or None)."""
    where = "fmi-ls-manifest.xml"
    inputs = {i.name: i for i in graph.input}
    outputs = {o.name: o for o in graph.output}
    roles = {}

    def claim(tensor, pool, kind, element, variable=None):
        if tensor not in pool:
            errors.append(f"{where}: <{element}> names '{tensor}', which is not a graph {kind}")
            return None
        if tensor in roles:
            errors.append(f"{where}: graph {kind} '{tensor}' is named twice")
            return None
        roles[tensor] = (element, variable)
        return pool[tensor]

    def variable_of(element, attributes):
        v = variables.get(attributes["valueReference"])
        if v is None:
            errors.append(f"{where}: <{element}> for '{attributes['tensor']}': no variable has "
                          f"the value reference {attributes['valueReference']}")
        return v

    def check_type(value_info, v, what, scalar_allowed=False):
        if v.elem_type() is None:
            errors.append(f"{what}: variable '{v.name}' of type {v.type} cannot be in the graph")
            return
        if value_info.type.tensor_type.elem_type != v.elem_type():
            errors.append(f"{what}: data type "
                          f"{onnx.TensorProto.DataType.Name(value_info.type.tensor_type.elem_type)}"
                          f" for variable '{v.name}' of type {v.type}")
        shape, want = tensor_shape(value_info), v.shape(variables)
        if want is None:
            errors.append(f"{what}: a dimension of variable '{v.name}' is not a number")
        elif shape is not None and shape != want and not (scalar_allowed and shape == ()):
            errors.append(f"{what}: shape {list(shape)}, variable '{v.name}' has the dimensions "
                          f"{list(want)}")

    # Inputs
    seen_vr, n_time = set(), 0
    for element, a in binding.inputs:
        if element == "Time":
            n_time += 1
            i = claim(a["tensor"], inputs, "input", element)
            if i is not None and (i.type.tensor_type.elem_type != DOUBLE or tensor_shape(i) != ()):
                errors.append(f"{where}: the time input '{a['tensor']}' is not a DOUBLE scalar")
        elif element == "Variable":
            v = variable_of(element, a)
            i = claim(a["tensor"], inputs, "input", element, v)
            if v is None or i is None:
                continue
            if v.vr in seen_vr:
                errors.append(f"{where}: variable '{v.name}' is bound to two graph inputs")
            seen_vr.add(v.vr)
            if v.causality == "independent":
                errors.append(f"{where}: the independent variable '{v.name}' is bound with "
                              "<Variable>, not <Time>")
            check_type(i, v, f"graph input '{a['tensor']}'")
        else:
            i = claim(a["tensor"], inputs, "input", element)
            if i is not None and i.type.tensor_type.elem_type != DOUBLE:
                errors.append(f"{where}: the delay input '{a['tensor']}' is not DOUBLE")
            for key, role in (("expression", "DelayExpression"), ("delayTime", "DelayTime")):
                o = claim(a[key], outputs, "output", role)
                if o is None or i is None:
                    continue
                if o.type.tensor_type.elem_type != DOUBLE:
                    errors.append(f"graph output '{a[key]}' is not DOUBLE")
                if key == "expression" and tensor_shape(o) != tensor_shape(i):
                    errors.append(f"graph output '{a[key]}' has not the shape of the delay "
                                  f"input '{a['tensor']}'")
                if key == "delayTime" and tensor_shape(o) != ():
                    errors.append(f"graph output '{a[key]}' is not a scalar")
    if n_time > 1:
        errors.append(f"{where}: more than one <Time>")
    for name in inputs:
        if name not in roles:
            errors.append(f"{where}: graph input '{name}' is not in <Inputs>")

    # Outputs
    input_of = {v.vr: t for t, (e, v) in roles.items() if e == "Variable" and v is not None}
    deps = dependencies(graph)
    parameter_inputs = {t for t, (e, v) in roles.items()
                        if e == "Variable" and v is not None and v.is_parameter()}
    seen = set()
    for element, a in binding.outputs:
        if element in ("Residual", "InitialResidual"):
            o = claim(a["tensor"], outputs, "output", element)
            if o is not None and o.type.tensor_type.elem_type != DOUBLE:
                errors.append(f"residual '{a['tensor']}' is not DOUBLE")
        elif element == "Assertion":
            o = claim(a["tensor"], outputs, "output", element)
            if o is not None and o.type.tensor_type.elem_type != BOOL:
                errors.append(f"assertion '{a['tensor']}' is not BOOL")
        else:
            v = variable_of(element, a)
            o = claim(a["tensor"], outputs, "output", element, v)
            if v is None or o is None:
                continue
            what = f"<{element}> of variable '{v.name}'"
            if (element, v.vr) in seen:
                errors.append(f"{where}: {what} is given twice")
            seen.add((element, v.vr))
            check_type(o, v, f"graph output '{a['tensor']}'", scalar_allowed=True)
            if element == "Nominal" and v.type not in FLOAT_TYPES:
                errors.append(f"{what}: only a floating point variable has a nominal value")
            if element in ("Min", "Max") and v.type == "Boolean":
                errors.append(f"{what}: a Boolean variable has no min and max")
            if element == "Start" and v.initial == "exact":
                errors.append(f"{what}: the variable has initial=\"exact\", its start value is "
                              "the literal")
            if element == "Start" and v.causality in ("input", "independent"):
                errors.append(f"{what}: the variable is an input")
            extra = deps.get(a["tensor"], set()) - parameter_inputs
            if extra:
                errors.append(f"{what} depends on {sorted(extra)}: an attribute can depend on "
                              "parameters only")
    for name in outputs:
        if name not in roles:
            errors.append(f"{where}: graph output '{name}' is not in <Outputs>")

    # Calculated parameters
    starts = {v.vr: t for t, (e, v) in roles.items() if e == "Start" and v is not None}
    for vr, tensor in input_of.items():
        v = variables[vr]
        if v.causality == "calculatedParameter" and vr not in starts:
            errors.append(f"calculated parameter '{v.name}' is a graph input without <Start>")
        if v.causality == "parameter" and v.initial == "calculated":
            errors.append(f"modelDescription.xml: parameter '{v.name}' has initial=\"calculated\": "
                          "FMI 3.0 requires the causality calculatedParameter")
    # a calculated parameter must not depend on itself
    for vr, tensor in starts.items():
        if variables[vr].causality != "calculatedParameter":
            continue
        reached, todo = set(), [vr]
        while todo:
            for name in deps.get(starts.get(todo.pop(), ""), set()):
                w = roles[name][1] if name in roles else None
                if w is not None and w.vr not in reached:
                    reached.add(w.vr)
                    todo.append(w.vr)
        if vr in reached:
            errors.append(f"calculated parameter '{variables[vr].name}' depends on itself")

    # Derivatives and the number of unknowns
    differentiated = set()
    for vr in input_of:
        v = variables[vr]
        if v.derivative is None:
            continue
        x = variables.get(v.derivative)
        if x is None:
            errors.append(f"modelDescription.xml: the derivative attribute of '{v.name}' names "
                          "no variable")
            continue
        differentiated.add(x.vr)
        if v.shape(variables) != x.shape(variables):
            errors.append(f"modelDescription.xml: '{v.name}' has not the dimensions of "
                          f"'{x.name}', of which it is the derivative")
    n_unknowns = 0
    for vr in input_of:
        v = variables[vr]
        shape = v.shape(variables)
        if (v.is_parameter() or v.causality in ("input", "independent")
                or vr in differentiated or shape is None):
            continue
        n_unknowns += int(np.prod(shape))
    shapes = [tensor_shape(outputs[t]) for t, (e, _) in roles.items() if e == "Residual"]
    if None not in shapes:
        n_residuals = sum(int(np.prod(s)) for s in shapes)
        if n_residuals != n_unknowns:
            errors.append(f"{n_residuals} residual elements for {n_unknowns} unknowns "
                          "(derivatives and algebraic variables)")
    return roles


def check_names(binding, graph, roles, errors):
    """The compatibility names (appendix A of the specification)."""
    input_names = [i.name for i in graph.input]
    output_names = [o.name for o in graph.output]

    def expect(tensor, name, what):
        if tensor != name:
            errors.append(f"compatibility names: {what} '{tensor}' should be named '{name}'")

    delays = {}
    n_delay = 0
    for name in input_names:
        element, v = roles.get(name, (None, None))
        if element == "Time":
            expect(name, "time", "the time input")
        elif element == "Variable" and v is not None:
            expect(name, v.name, f"the input of variable '{v.name}'")
            if name == "time" or re.fullmatch(r"__delay_\d+", name):
                errors.append(f"compatibility names: the variable '{name}' has a reserved name")
        elif element == "Delay":
            expect(name, f"__delay_{n_delay}", "the delay input")
            delays[name] = n_delay
            n_delay += 1
    for element, a in binding.inputs:
        if element == "Delay" and a["tensor"] in delays:
            n = delays[a["tensor"]]
            expect(a["expression"], f"delay_expr[{n}]", "the delayed expression")
            expect(a["delayTime"], f"delay_time[{n}]", "the delay time")
    input_of = {v.vr: t for t, (e, v) in roles.items() if e == "Variable" and v is not None}
    counters = {"Residual": 0, "InitialResidual": 0, "Assertion": 0}
    prefixes = {"Residual": "eq", "InitialResidual": "init_eq", "Assertion": "assert"}
    for name in output_names:
        element, v = roles.get(name, (None, None))
        if element in counters:
            expect(name, f"{prefixes[element]}[{counters[element]}]", f"the {element}")
            counters[element] += 1
        elif element in ATTRIBUTES and v is not None:
            if v.vr not in input_of:
                errors.append(f"compatibility names: variable '{v.name}' has the attribute "
                              f"output '{name}' but is not a graph input")
            else:
                expect(name, f"{element.lower()}[{input_names.index(input_of[v.vr])}]",
                       f"the {element.lower()} of variable '{v.name}'")


def evaluate(model, roles, variables, errors, warnings):
    """Evaluate the graph with the ONNX reference implementation: at the start values
    and at random points; the outputs have their declared types and shapes, are
    reproducible and are numbers at the start values."""
    graph = model.graph
    try:
        session = onnx.reference.ReferenceEvaluator(model)
    except Exception as e:
        errors.append(f"evaluation: the ONNX reference implementation rejects the model: {e}")
        return
    rng = np.random.default_rng(0)

    def random_point():
        point = {}
        for i in graph.input:
            shape = tensor_shape(i)
            if i.type.tensor_type.elem_type == BOOL:
                point[i.name] = rng.random(shape) < 0.5
            else:
                point[i.name] = np.asarray(rng.uniform(0.5, 1.5, shape), dtype=np.float64)
        return point

    def run(point):
        return dict(zip([o.name for o in graph.output], session.run(None, point)))

    # The start values; calculated parameters from their Start outputs
    point = random_point()
    for name, (element, v) in roles.items():
        if element == "Variable" and v is not None and v.start(variables) is not None:
            point[name] = v.start(variables)
        elif element == "Time":
            point[name] = np.float64(0.0)
    calculated = {name: v for name, (e, v) in roles.items()
                  if e == "Variable" and v is not None and v.causality == "calculatedParameter"}
    starts = {v.vr: name for name, (e, v) in roles.items() if e == "Start" and v is not None}
    try:
        for _ in range(len(calculated) + 1):
            values = run(point)
            for name, v in calculated.items():
                if v.vr in starts:
                    point[name] = np.broadcast_to(values[starts[v.vr]], point[name].shape).copy()
        points = [point, random_point(), random_point()]
        results = [run(p) for p in points]
        again = run(points[0])
    except Exception as e:
        errors.append(f"evaluation: {type(e).__name__}: {e}")
        return

    for o in graph.output:
        want_type = np.bool_ if o.type.tensor_type.elem_type == BOOL else np.float64
        for k, values in enumerate(results):
            y = np.asarray(values[o.name])
            if y.dtype != want_type:
                errors.append(f"evaluation: output '{o.name}' has the data type {y.dtype}")
                break
            if tensor_shape(o) is not None and y.shape != tensor_shape(o):
                errors.append(f"evaluation: output '{o.name}' has the shape {list(y.shape)}, "
                              f"declared {list(tensor_shape(o))}")
                break
        y0, y1 = np.asarray(results[0][o.name]), np.asarray(again[o.name])
        if y0.shape != y1.shape or not np.array_equal(y0, y1, equal_nan=y0.dtype != np.bool_):
            errors.append(f"evaluation: output '{o.name}' is not reproducible")
        element = roles.get(o.name, (None, None))[0]
        if y0.dtype == np.float64 and np.isnan(y0).any():
            if element in ATTRIBUTES:
                errors.append(f"evaluation: attribute output '{o.name}' is NaN at the start "
                              "values")
            else:
                warnings.append(f"evaluation: output '{o.name}' is NaN at the start values")
        if element == "Nominal" and not (y0 > 0).all():
            errors.append(f"evaluation: nominal value '{o.name}' is not positive at the start "
                          "values")
        if element in ATTRIBUTES:
            v = roles[o.name][1]
            literal = v.element.get(element.lower()) if v is not None else None
            if literal is not None and v.causality != "calculatedParameter":
                try:
                    same = np.allclose(y0, np.array(literal.split(), dtype=np.float64).reshape(
                        y0.shape if len(literal.split()) > 1 else ()))
                except ValueError:
                    same = False
                if not same:
                    warnings.append(f"the literal {element.lower()}=\"{literal}\" of '{v.name}' "
                                    f"is not the value of '{o.name}' at the start values")


def check_model_description(model_description, variables, errors, warnings):
    version = model_description.get("fmiVersion", "")
    if not version.startswith("3."):
        errors.append(f"modelDescription.xml: fmiVersion '{version}', expected 3.x")
    for v in variables.values():
        if v.element.get("start") is not None and v.elem_type() is not None \
                and v.shape(variables) is not None and v.start(variables) is None:
            errors.append(f"modelDescription.xml: the start value '{v.element.get('start')}' of "
                          f"'{v.name}' is not a list of {int(np.prod(v.shape(variables)))} "
                          "values, or one")
    for d in model_description.findall("ModelStructure/ContinuousStateDerivative"):
        if d.get("dependencies") == "" and len(variables) > 1:
            warnings.append("modelDescription.xml: a <ContinuousStateDerivative> has "
                            "dependencies=\"\", which says that it depends on nothing")
            break


def check(folder, names_only=False, evaluation=True):
    """Returns the lists of errors and warnings for an unpacked FMU."""
    errors, warnings = [], []
    folder = Path(folder)
    ls_dir = LEGACY_DIR if names_only else LS_DIR
    paths = [folder / "modelDescription.xml", folder / ls_dir / "fmi-ls-manifest.xml",
             folder / ls_dir / "model.onnx"]
    for p in paths:
        if not p.is_file():
            errors.append(f"{p.relative_to(folder)} is missing")
    if errors:
        return errors, warnings
    try:
        model_description = ET.parse(paths[0]).getroot()
        manifest = ET.parse(paths[1]).getroot()
    except ET.ParseError as e:
        return [f"not well-formed XML: {e}"], warnings
    try:
        model = onnx.load(str(paths[2]), load_external_data=False)
    except Exception as e:
        return [f"model.onnx cannot be read: {e}"], warnings

    variables = read_variables(model_description, errors)
    check_model_description(model_description, variables, errors, warnings)
    binding = read_manifest(manifest, errors, legacy=names_only)
    check_graph(model, errors)
    if names_only:
        binding = binding_from_names(model.graph, variables, errors)
    elif binding is None:
        errors.append("fmi-ls-manifest.xml: no <Inputs> and <Outputs>")
        return errors, warnings
    roles = check_binding(binding, model.graph, variables, errors, warnings)
    check_names(binding, model.graph, roles, errors)
    if evaluation and not errors:
        evaluate(model, roles, variables, errors, warnings)
    return errors, warnings


def main(arguments):
    options = {a for a in arguments if a.startswith("--")}
    targets = [a for a in arguments if not a.startswith("--")]
    if not targets or options - {"--names-only", "--no-evaluation"}:
        print(__doc__)
        return 2
    failed = False
    for target in targets:
        with tempfile.TemporaryDirectory() as tmp:
            folder = target
            if Path(target).is_file():
                with zipfile.ZipFile(target) as z:
                    z.extractall(tmp)
                folder = tmp
            errors, warnings = check(folder, "--names-only" in options,
                                     "--no-evaluation" not in options)
        for w in warnings:
            print(f"{target}: warning: {w}")
        for e in errors:
            print(f"{target}: error: {e}")
        print(f"{target}: {'FAILED' if errors else 'OK'}")
        failed = failed or bool(errors)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
