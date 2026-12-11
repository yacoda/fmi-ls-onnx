#!/usr/bin/env python3
"""Check an FMU, or an unpacked FMU folder, against the layered standard
com.yacoda.fmi-ls-onnx (docs/index.adoc).

Usage: check_ls_onnx.py [--legacy] [--no-evaluation] fmu-or-folder...

  --legacy         the folder is in the legacy form, the directory
                   extra/org.lacemodelica.ls-onnx-serialization with a
                   manifest without content: derive the binding from the
                   tensor names (appendix A of the specification) and check
                   the rest
  --no-evaluation  do not evaluate the graph

The graph is evaluated with the ONNX reference implementation, after the Der
nodes are replaced by their expansion (expand_der.py, with its limits: a model
with a Der that it cannot expand is not evaluated, with a warning). The bodies
of Atan2 and Interp1 in the model are compared with the definition of the
operators at points that cover their special cases (reference_functions.py). A graph with
symbolic dimensions is evaluated for the start values of the structural
parameters and for one other value of each.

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

from expand_der import DerError, expand_der, has_der
from reference_functions import SIGNATURES, function_problems, table_problems

LS_NAME = "com.yacoda.fmi-ls-onnx"
LS_VERSION = "0.3"
LS_DIR = "extra/" + LS_NAME
LS_DOMAIN = LS_NAME
LS_DOMAIN_VERSION = 2
# Version 1 of the domain has Der only (layered standard 0.2.0).
LS_DOMAIN_VERSIONS = {1: {"Der"}, 2: {"Der", "Atan2", "Interp1"}}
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
OF_VARIABLE = ("Value",) + ATTRIBUTES
RESIDUALS = ("Residual", "InitialResidual")
# element -> (required attributes, optional attributes)
INPUT_ELEMENTS = {"Time": ({"tensor"}, set()),
                  "Variable": ({"tensor", "valueReference"}, set()),
                  "Delay": ({"tensor", "expression", "delayTime"}, {"delayMax"})}
OUTPUT_ELEMENTS = {"Residual": ({"tensor"}, {"solvedFor"}),
                   "InitialResidual": ({"tensor"}, {"solvedFor"}),
                   "Assertion": ({"tensor"}, {"level", "message"}),
                   **{a: ({"tensor", "valueReference"}, set()) for a in OF_VARIABLE}}


# The model description

class Variable:
    def __init__(self, element):
        self.element = element
        self.type = element.tag
        self.name = element.get("name")
        self.vr = element.get("valueReference")
        self.causality = element.get("causality", "local")
        self.variability = element.get(
            "variability", "continuous" if self.type in FLOAT_TYPES else "discrete")
        self.initial = element.get("initial")
        self.derivative = element.get("derivative")

    def dimensions(self):
        """Per <Dimension>: the number, or the value reference of the structural parameter."""
        return [int(d.get("start")) if d.get("start") is not None else d.get("valueReference")
                for d in self.element.findall("Dimension")]

    def shape(self, variables, sizes=None):
        """The dimensions as numbers, None if one is not known. sizes: the values of
        structural parameters by value reference, where not their start values."""
        shape = []
        for d in self.dimensions():
            if isinstance(d, str):
                size = variables.get(d)
                d = (sizes or {}).get(d, size.integer_start() if size is not None else None)
            if d is None:
                return None
            shape.append(d)
        return tuple(shape)

    def integer_start(self):
        start = self.element.get("start", "")
        return int(start) if start.isdigit() else None

    def is_parameter(self):
        return self.causality in PARAMETER_CAUSALITIES or self.variability == "constant"

    def start(self, variables, sizes=None):
        """The literal start value as an array of the shape of the variable, or None."""
        text = self.element.get("start")
        shape = self.shape(variables, sizes)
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

def tensor_dims(value_info):
    """The shape of a graph input or output: per dimension a number, the name of a
    symbolic dimension, or None if it is open. None if there is no shape."""
    t = value_info.type.tensor_type
    if not t.HasField("shape"):
        return None
    return [d.dim_value if d.HasField("dim_value") else d.dim_param if d.dim_param else None
            for d in t.shape.dim]


def subgraphs(node):
    for a in node.attribute:
        if a.type == onnx.AttributeProto.GRAPH:
            yield a.g
        elif a.type == onnx.AttributeProto.GRAPHS:
            yield from a.graphs


def is_der(node):
    return node.domain == LS_DOMAIN and node.op_type == "Der"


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
    ls_version = opsets.get(LS_DOMAIN, LS_DOMAIN_VERSION)
    if ls_version not in LS_DOMAIN_VERSIONS:
        errors.append(f"model.onnx: operator set {opsets[LS_DOMAIN]} of the domain {LS_DOMAIN}, "
                      f"{LS_DOMAIN_VERSION} is required")
    else:
        for op in sorted({n.op_type for n in model.graph.node if n.domain == LS_DOMAIN}
                         - LS_DOMAIN_VERSIONS[ls_version]):
            errors.append(f"model.onnx: {op} is not in operator set {ls_version} of the domain "
                          f"{LS_DOMAIN}, {LS_DOMAIN_VERSION} is required")
    if model.training_info:
        errors.append("model.onnx: has training information")

    graph = model.graph
    functions = {(f.domain, f.name): f for f in model.functions}
    for f in model.functions:
        if f.domain == "" or f.domain.startswith("ai.onnx"):
            errors.append(f"model.onnx: function {f.name} is in the reserved domain '{f.domain}'")
        if f.domain == LS_DOMAIN:
            # the body of an operator of the layered standard
            if f.name not in SIGNATURES:
                errors.append(f"model.onnx: {LS_DOMAIN} has no operator {f.name} that is a "
                              "function")
                continue
            foreign = sorted({n.op_type for n in f.node
                              if n.domain not in ("", "ai.onnx")
                              or n.op_type not in CORE_OPERATORS})
            if foreign:
                errors.append(f"model.onnx: the body of {f.name} has {foreign}: only core "
                              "operators of the default domain are allowed")
            else:
                errors.extend(f"model.onnx: {p}" for p in function_problems(f))
        if {o.domain: o.version for o in f.opset_import}.get("") != OPSET:
            errors.append(f"model.onnx: function {f.name} does not import operator set {OPSET} "
                          "of the default domain")

    def check_nodes(nodes, where, stack, top):
        for n in nodes:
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
            elif n.domain == LS_DOMAIN:
                if n.op_type in SIGNATURES:
                    if (LS_DOMAIN, n.op_type) not in functions:
                        errors.append(f"model.onnx: {n.op_type} {where} is used, but the model "
                                      "has no function with its body")
                    if n.op_type == "Interp1":
                        given = {a.name: a.i for a in n.attribute}
                        if (set(given) != {"interpolation", "extrapolation"}
                                or given["interpolation"] not in (0, 1)
                                or given["extrapolation"] not in (0, 1, 2)):
                            errors.append(f"model.onnx: Interp1 {where} has the attributes "
                                          f"{given}: expected interpolation 0 or 1 and "
                                          "extrapolation 0, 1 or 2")
                elif n.op_type != "Der":
                    errors.append(f"model.onnx: {LS_DOMAIN} has no operator {n.op_type}")
                elif not top:
                    errors.append(f"model.onnx: Der {where}: only a node of the graph itself "
                                  "can be a Der")
                elif len(n.input) != 1 or len(n.output) != 1 or n.attribute:
                    errors.append("model.onnx: Der has one input, one output and no attributes")
            else:
                key = (n.domain, n.op_type)
                if key not in functions:
                    errors.append(f"model.onnx: node {n.domain}.{n.op_type} {where} is not a "
                                  "function of the model")
                elif key in stack:
                    errors.append(f"model.onnx: function {n.domain}.{n.op_type} is recursive")
                elif key not in checked:
                    checked.add(key)
                    check_nodes(functions[key].node, f"in function {n.op_type}", stack + [key],
                                False)
            for g in subgraphs(n):
                check_nodes(g.node, f"in a subgraph of {n.op_type} {where}", stack, False)

    checked = set()
    check_nodes(graph.node, "in the graph", [], True)
    for key, f in functions.items():
        if key not in checked:
            checked.add(key)
            check_nodes(f.node, f"in function {f.name}", [key], False)

    constants = {i.name: onnx.numpy_helper.to_array(i) for i in graph.initializer}
    for n in graph.node:
        if n.domain == LS_DOMAIN and n.op_type == "Interp1" and len(n.input) == 3 \
                and n.input[1] in constants and n.input[2] in constants:
            given = {a.name: a.i for a in n.attribute}
            for p in table_problems(constants[n.input[1]], constants[n.input[2]],
                                    given.get("interpolation"), given.get("extrapolation")):
                errors.append(f"model.onnx: Interp1 with the breakpoints '{n.input[1]}': {p}")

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
            if tensor_dims(v) is None:
                errors.append(f"{where} has no shape")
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


def dependencies(graph, derivatives):
    """For each tensor of the graph, the set of graph inputs it depends on. The
    output of a Der depends on what its argument depends on, and on the derivatives
    of those inputs."""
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
        if is_der(n):
            d |= {derivatives[i] for i in d if isinstance(derivatives.get(i), str)}
        for o in n.output:
            deps[o] = d
    return deps


# The manifest

class Binding:
    """What the manifest says about the graph inputs and outputs."""

    def __init__(self):
        self.dimensions = {}  # name of a symbolic dimension -> value reference
        self.inputs = []      # (element name, attributes)
        self.outputs = []

    def derivatives(self, variables):
        """For each graph input: the graph input that is its time derivative, 1.0 for
        time, 0.0 for a parameter, None if it has none."""
        input_of = {a["valueReference"]: a["tensor"] for e, a in self.inputs if e == "Variable"}
        result = {}
        for element, a in self.inputs:
            result[a["tensor"]] = 1.0 if element == "Time" else None
            v = variables.get(a.get("valueReference"))
            if v is not None and v.is_parameter():
                result[a["tensor"]] = 0.0
        for vr, tensor in input_of.items():
            v = variables.get(vr)
            if v is not None and v.derivative in input_of and not v.is_parameter():
                result[input_of[v.derivative]] = tensor
        return result


def read_manifest(manifest, errors, legacy=False):
    """The binding of the manifest, None if it has no content."""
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
    if children not in (["Inputs", "Outputs"], ["Dimensions", "Inputs", "Outputs"]):
        errors.append(f"{where}: the content is {children}, expected <Dimensions> (optional), "
                      "<Inputs>, <Outputs>")
    binding = Binding()
    for e in manifest.findall("Dimensions/*"):
        if e.tag != "Dimension" or set(e.attrib) != {"name", "valueReference"}:
            errors.append(f"{where}: <Dimensions> holds <Dimension name valueReference>, found "
                          f"<{e.tag}> with {sorted(e.attrib)}")
        elif e.get("name") in binding.dimensions:
            errors.append(f"{where}: the dimension '{e.get('name')}' is given twice")
        else:
            binding.dimensions[e.get("name")] = e.get("valueReference")
    for parent, allowed, entries in (("Inputs", INPUT_ELEMENTS, binding.inputs),
                                     ("Outputs", OUTPUT_ELEMENTS, binding.outputs)):
        for e in manifest.findall(parent + "/*"):
            if e.tag not in allowed:
                errors.append(f"{where}: unknown element <{e.tag}> in <{parent}>")
                continue
            required, optional = allowed[e.tag]
            given = set(e.attrib)
            if required - given or given - required - optional:
                errors.append(f"{where}: <{e.tag}> has the attributes {sorted(given)}, expected "
                              f"{sorted(required)} and optionally {sorted(optional)}")
                if required - given:
                    continue
            if e.tag == "Assertion" and e.get("level", "error") not in ("error", "warning"):
                errors.append(f"{where}: <Assertion> has the level '{e.get('level')}'")
            entries.append((e.tag, dict(e.attrib)))
    return binding


def binding_from_names(graph, variables, errors):
    """The binding that the tensor names of the legacy form give (appendix A of the
    specification)."""
    by_name = {v.name: v for v in variables.values()}
    binding = Binding()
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
    for name in (o.name for o in graph.output):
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
            v = by_name[input_names[n]]
            # the start of a parameter is its value
            if element == "Start" and v.is_parameter():
                element = "Value"
            binding.outputs.append((element, {"tensor": name, "valueReference": v.vr}))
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
    groups = [("Inputs", binding.inputs), ("Outputs", binding.outputs)]
    if binding.dimensions:
        groups.insert(0, ("Dimensions", [("Dimension", {"name": n, "valueReference": vr})
                                         for n, vr in binding.dimensions.items()]))
    for parent, entries in groups:
        lines.append(f"    <{parent}>")
        for element, attributes in entries:
            text = " ".join(f'{k}="{escape(v)}"' for k, v in attributes.items())
            lines.append(f"        <{element} {text}/>")
        lines.append(f"    </{parent}>")
    lines.append("</fmiLayeredStandardManifest>")
    return "\n".join(lines) + "\n"


# The rules that tie the manifest, the graph and the model description together

class Roles:
    """The meaning of each graph input and output, and of the variables."""

    def __init__(self):
        self.of = {}            # tensor name -> (element name, variable or None)
        self.input_of = {}      # value reference -> tensor name
        self.differentiated = set()
        self.unknowns = []      # the value references of the derivatives and algebraic variables
        self.solved = []        # (residual tensor, input tensor of the variable)
        self.delays = []        # attributes of the <Delay> elements


def check_binding(binding, graph, variables, errors):
    where = "fmi-ls-manifest.xml"
    inputs = {i.name: i for i in graph.input}
    outputs = {o.name: o for o in graph.output}
    roles = Roles()

    def claim(tensor, pool, kind, element, variable=None):
        if tensor not in pool:
            errors.append(f"{where}: <{element}> names '{tensor}', which is not a graph {kind}")
            return None
        if tensor in roles.of:
            errors.append(f"{where}: graph {kind} '{tensor}' is named twice")
            return None
        roles.of[tensor] = (element, variable)
        return pool[tensor]

    def variable_of(element, a, key="valueReference"):
        v = variables.get(a[key])
        if v is None:
            errors.append(f"{where}: <{element}> for '{a['tensor']}': no variable has the value "
                          f"reference {a[key]}")
        return v

    def is_type(value_info, elem_type):
        return value_info.type.tensor_type.elem_type == elem_type

    def check_dims(value_info, open_allowed=False):
        """Every dimension is a number or a symbolic dimension of the manifest."""
        for d in tensor_dims(value_info) or []:
            if d is None and not open_allowed:
                errors.append(f"'{value_info.name}' has a dimension without a size")
            elif isinstance(d, str) and d not in binding.dimensions:
                errors.append(f"'{value_info.name}': the symbolic dimension '{d}' is not in "
                              "<Dimensions>")

    def check_variable(value_info, v, what, scalar_allowed=False):
        """The type and the dimensions of the tensor are those of the variable."""
        if v.elem_type() is None:
            errors.append(f"{what}: variable '{v.name}' of type {v.type} cannot be in the graph")
            return
        if not is_type(value_info, v.elem_type()):
            errors.append(f"{what}: data type "
                          f"{onnx.TensorProto.DataType.Name(value_info.type.tensor_type.elem_type)}"
                          f" for variable '{v.name}' of type {v.type}")
        dims, want = tensor_dims(value_info), v.dimensions()
        if dims is None or (scalar_allowed and dims == []):
            return
        fits = len(dims) == len(want)
        for d, w in zip(dims, want):
            if isinstance(w, int):
                fits = fits and d == w
            elif w in binding.dimensions.values():
                fits = fits and isinstance(d, str) and binding.dimensions.get(d) == w
            else:
                size = variables.get(w)
                fits = fits and size is not None and d == size.integer_start()
        if not fits:
            shown = [f"<valueReference {w}>" if isinstance(w, str) else w for w in want]
            errors.append(f"{what}: shape {dims}, variable '{v.name}' has the dimensions {shown}")

    # Symbolic dimensions
    for name, vr in binding.dimensions.items():
        v = variables.get(vr)
        if v is None:
            errors.append(f"{where}: <Dimension> '{name}': no variable has the value reference "
                          f"{vr}")
        elif v.causality != "structuralParameter" or v.type != "UInt64":
            errors.append(f"{where}: <Dimension> '{name}': variable '{v.name}' is not a "
                          "structural parameter of type UInt64")
        elif v.integer_start() is None:
            errors.append(f"{where}: <Dimension> '{name}': '{v.name}' has no start value")

    # Inputs
    n_time = 0
    for element, a in binding.inputs:
        if element == "Time":
            n_time += 1
            i = claim(a["tensor"], inputs, "input", element)
            if i is not None and (not is_type(i, DOUBLE) or tensor_dims(i) != []):
                errors.append(f"{where}: the time input '{a['tensor']}' is not a DOUBLE scalar")
        elif element == "Variable":
            v = variable_of(element, a)
            i = claim(a["tensor"], inputs, "input", element, v)
            if v is None or i is None:
                continue
            if v.vr in roles.input_of:
                errors.append(f"{where}: variable '{v.name}' is bound to two graph inputs")
            roles.input_of[v.vr] = a["tensor"]
            if v.causality == "independent":
                errors.append(f"{where}: the independent variable '{v.name}' is bound with "
                              "<Variable>, not <Time>")
            check_dims(i)
            check_variable(i, v, f"graph input '{a['tensor']}'")
        else:
            i = claim(a["tensor"], inputs, "input", element)
            roles.delays.append(a)
            if i is not None:
                check_dims(i)
                if not is_type(i, DOUBLE):
                    errors.append(f"{where}: the delay input '{a['tensor']}' is not DOUBLE")
            for key, role in (("expression", "DelayExpression"), ("delayTime", "DelayTime"),
                              ("delayMax", "DelayMax")):
                if key not in a:
                    continue
                o = claim(a[key], outputs, "output", role)
                if o is None or i is None:
                    continue
                if not is_type(o, DOUBLE):
                    errors.append(f"graph output '{a[key]}' is not DOUBLE")
                if key == "expression" and tensor_dims(o) != tensor_dims(i):
                    errors.append(f"graph output '{a[key]}' has not the shape of the delay "
                                  f"input '{a['tensor']}'")
                if key != "expression" and tensor_dims(o) != []:
                    errors.append(f"graph output '{a[key]}' is not a scalar")
    if n_time > 1:
        errors.append(f"{where}: more than one <Time>")
    for name in inputs:
        if name not in roles.of:
            errors.append(f"{where}: graph input '{name}' is not in <Inputs>")

    # Derivatives, unknowns
    for vr in roles.input_of:
        v = variables[vr]
        if v.derivative is None or v.is_parameter():
            continue
        x = variables.get(v.derivative)
        if x is None:
            errors.append(f"modelDescription.xml: the derivative attribute of '{v.name}' names "
                          "no variable")
            continue
        roles.differentiated.add(x.vr)
        if v.dimensions() != x.dimensions():
            errors.append(f"modelDescription.xml: '{v.name}' has not the dimensions of "
                          f"'{x.name}', of which it is the derivative")
    states_and_unknowns = [vr for vr in roles.input_of
                           if not variables[vr].is_parameter()
                           and variables[vr].causality not in ("input", "independent")]
    roles.unknowns = [vr for vr in states_and_unknowns if vr not in roles.differentiated]

    derivatives = binding.derivatives(variables)
    deps = dependencies(graph, derivatives)
    parameter_inputs = {t for vr, t in roles.input_of.items() if variables[vr].is_parameter()}

    def parameters_only(tensor, what):
        extra = deps.get(tensor, set()) - parameter_inputs
        if extra:
            errors.append(f"{what} depends on {sorted(extra)}: it can depend on parameters only")

    # Outputs
    seen, solved_for = set(), set()
    for element, a in binding.outputs:
        if element in RESIDUALS:
            o = claim(a["tensor"], outputs, "output", element)
            if o is None:
                continue
            check_dims(o, open_allowed=True)
            if not is_type(o, DOUBLE):
                errors.append(f"residual '{a['tensor']}' is not DOUBLE")
            if "solvedFor" not in a:
                continue
            v = variable_of(element, a, "solvedFor")
            if v is None:
                continue
            what = f"residual '{a['tensor']}' solved for '{v.name}'"
            allowed = roles.unknowns if element == "Residual" else states_and_unknowns
            if v.vr not in roles.input_of:
                errors.append(f"{what}: the variable is not bound to a graph input")
                continue
            if v.vr not in allowed:
                errors.append(f"{what}: the variable is not an unknown")
            if (element, v.vr) in solved_for:
                errors.append(f"{what}: another residual is solved for the same variable")
            solved_for.add((element, v.vr))
            if tensor_dims(o) != tensor_dims(inputs[roles.input_of[v.vr]]):
                errors.append(f"{what}: the residual has not the shape of the variable")
            else:
                roles.solved.append((a["tensor"], roles.input_of[v.vr]))
        elif element == "Assertion":
            o = claim(a["tensor"], outputs, "output", element)
            if o is not None:
                check_dims(o, open_allowed=True)
                if not is_type(o, BOOL):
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
            check_dims(o)
            check_variable(o, v, f"graph output '{a['tensor']}'",
                           scalar_allowed=element != "Value")
            parameters_only(a["tensor"], what)
            if element == "Value" and v.causality != "calculatedParameter":
                errors.append(f"{what}: only a variable with causality calculatedParameter has "
                              f"a <Value>, this one has causality {v.causality}")
            if element == "Start":
                if v.causality not in ("local", "output") or v.variability == "constant":
                    errors.append(f"{what}: only a variable with causality local or output that "
                                  "is not a constant has a <Start>")
                elif v.initial == "exact":
                    errors.append(f"{what}: the variable has initial=\"exact\", its start value "
                                  "is the literal")
            if element == "Nominal" and v.type not in FLOAT_TYPES:
                errors.append(f"{what}: only a floating point variable has a nominal value")
            if element in ("Min", "Max") and (v.type == "Boolean"
                                              or v.causality == "independent"):
                errors.append(f"{what}: the variable has no min and max")
    for a in roles.delays:
        if "delayMax" in a:
            parameters_only(a["delayMax"], f"the largest delay '{a['delayMax']}'")
    for name in outputs:
        if name not in roles.of:
            errors.append(f"{where}: graph output '{name}' is not in <Outputs>")

    # Calculated parameters
    values = {v.vr: t for t, (e, v) in roles.of.items() if e == "Value" and v is not None}
    for vr in roles.input_of:
        v = variables[vr]
        if v.causality == "calculatedParameter" and vr not in values:
            errors.append(f"calculated parameter '{v.name}' is a graph input without <Value>")
        if v.causality == "parameter" and v.initial == "calculated":
            errors.append(f"modelDescription.xml: parameter '{v.name}' has initial=\"calculated\": "
                          "FMI 3.0 requires the causality calculatedParameter")
    tensor_vr = {t: vr for vr, t in roles.input_of.items()}
    for vr in values:
        reached, todo = set(), [vr]
        while todo:
            for name in deps.get(values.get(todo.pop(), ""), set()):
                w = tensor_vr.get(name)
                if w is not None and w not in reached:
                    reached.add(w)
                    todo.append(w)
        if vr in reached:
            errors.append(f"calculated parameter '{variables[vr].name}' depends on itself")

    # Der
    for n in graph.node:
        if not is_der(n) or len(n.input) != 1:
            continue
        for name in sorted(deps.get(n.input[0], set())):
            element, v = roles.of.get(name, (None, None))
            if element == "Delay":
                errors.append(f"Der of '{n.input[0]}': the argument depends on the delay input "
                              f"'{name}'")
            elif element == "Variable" and v is not None and derivatives.get(name) is None:
                errors.append(f"Der of '{n.input[0]}': the argument depends on '{name}', and no "
                              f"graph input is bound to the derivative of variable '{v.name}'")

    return roles


def sizes_to_try(binding, variables):
    """The values of the structural parameters of <Dimensions>: the start values, and
    one other value of each where min and max allow."""
    start, other = {}, {}
    for vr in binding.dimensions.values():
        v = variables.get(vr)
        if v is None or v.integer_start() is None:
            return []
        n = v.integer_start()
        low = int(v.element.get("min", "0"))
        high = int(v.element.get("max", str(n + 1)))
        start[vr] = n
        other[vr] = n + 1 if n + 1 <= high else n - 1 if n - 1 >= low else n
    return [start] if other == start else [start, other]


def evaluate(model, binding, roles, variables, errors, warnings):
    """Evaluate the graph with the ONNX reference implementation: at the start values
    and at random points, for each set of sizes."""
    graph = model.graph
    if has_der(model):
        try:
            model = expand_der(model, binding.derivatives(variables))
            onnx.checker.check_model(model, full_check=True)
        except DerError as e:
            warnings.append(f"not evaluated: {e}")
            return
    try:
        session = onnx.reference.ReferenceEvaluator(model)
    except Exception as e:
        errors.append(f"evaluation: the ONNX reference implementation rejects the model: {e}")
        return
    rng = np.random.default_rng(0)
    output_names = [o.name for o in graph.output]

    def run(point):
        return dict(zip(output_names, session.run(None, point)))

    for sizes in sizes_to_try(binding, variables):
        at_start = all(variables[vr].integer_start() == n for vr, n in sizes.items())
        label = "" if at_start else f" with the sizes {sizes}"
        by_name = {name: sizes[vr] for name, vr in binding.dimensions.items()}

        def shape_of(value_info):
            return tuple(by_name[d] if isinstance(d, str) else d
                         for d in tensor_dims(value_info))

        def random_point():
            point = {}
            for i in graph.input:
                if i.type.tensor_type.elem_type == BOOL:
                    point[i.name] = rng.random(shape_of(i)) < 0.5
                else:
                    point[i.name] = np.asarray(rng.uniform(0.5, 1.5, shape_of(i)), np.float64)
            # a structural parameter that is a graph input has its value
            for vr, n in sizes.items():
                if vr in roles.input_of:
                    point[roles.input_of[vr]] = np.float64(n)
            return point

        # The start values; calculated parameters from their Value outputs
        point = random_point()
        for name, (element, v) in roles.of.items():
            if element == "Variable" and v is not None and v.vr not in sizes \
                    and v.start(variables, sizes) is not None:
                point[name] = v.start(variables, sizes)
            elif element == "Time":
                point[name] = np.float64(0.0)
        calculated = {v.vr: name for name, (e, v) in roles.of.items()
                      if e == "Variable" and v is not None
                      and v.causality == "calculatedParameter"}
        values = {v.vr: name for name, (e, v) in roles.of.items()
                  if e == "Value" and v is not None}

        def with_calculated(point):
            for _ in range(len(calculated)):
                result = run(point)
                for vr, name in calculated.items():
                    if vr in values:
                        point[name] = np.broadcast_to(result[values[vr]],
                                                      point[name].shape).copy()
            return point

        try:
            points = [with_calculated(p) for p in (point, random_point(), random_point())]
            results = [run(p) for p in points]
            again = run(points[0])
            # a residual solved for v changes by the change of v
            for residual, tensor in roles.solved:
                moved = dict(points[1])
                step = np.asarray(rng.uniform(0.5, 1.5, moved[tensor].shape))
                moved[tensor] = moved[tensor] + step
                change = np.asarray(run(moved)[residual]) - np.asarray(results[1][residual])
                if not np.allclose(change, step, rtol=1e-9, atol=1e-9):
                    errors.append(f"residual '{residual}' is not the variable of graph input "
                                  f"'{tensor}' minus an expression without it{label}")
        except Exception as e:
            errors.append(f"evaluation{label}: {type(e).__name__}: {e}")
            continue

        n_residuals = 0
        for o in graph.output:
            want_type = np.bool_ if o.type.tensor_type.elem_type == BOOL else np.float64
            dims = tensor_dims(o)
            element, v = roles.of.get(o.name, (None, None))
            for result in results:
                y = np.asarray(result[o.name])
                if y.dtype != want_type:
                    errors.append(f"evaluation: output '{o.name}' has the data type {y.dtype}")
                    break
                fits = len(y.shape) == len(dims) and all(
                    d is None or n == (by_name[d] if isinstance(d, str) else d)
                    for n, d in zip(y.shape, dims))
                if not fits:
                    errors.append(f"evaluation{label}: output '{o.name}' has the shape "
                                  f"{list(y.shape)}, declared {dims}")
                    break
            y0, y1 = np.asarray(results[0][o.name]), np.asarray(again[o.name])
            if element == "Residual":
                n_residuals += y0.size
            if y0.shape != y1.shape or not np.array_equal(y0, y1, equal_nan=y0.dtype != np.bool_):
                errors.append(f"evaluation: output '{o.name}' is not reproducible")
            if y0.dtype == np.float64 and np.isnan(y0).any():
                if element in OF_VARIABLE:
                    errors.append(f"evaluation: output '{o.name}' is NaN at the start values")
                else:
                    warnings.append(f"evaluation: output '{o.name}' is NaN at the start values")
            if element == "Nominal" and not (y0 > 0).all():
                errors.append(f"evaluation: nominal value '{o.name}' is not positive at the "
                              "start values")
            if element in ATTRIBUTES and at_start and v is not None:
                literal = v.element.get(element.lower())
                if literal is not None:
                    try:
                        same = np.allclose(y0, np.array(literal.split(), np.float64).reshape(
                            y0.shape if len(literal.split()) > 1 else ()))
                    except ValueError:
                        same = False
                    if not same:
                        warnings.append(f"the literal {element.lower()}=\"{literal}\" of "
                                        f"'{v.name}' is not the value of '{o.name}' at the "
                                        "start values")
        n_unknowns = sum(int(np.prod(variables[vr].shape(variables, sizes)))
                         for vr in roles.unknowns)
        if n_residuals != n_unknowns:
            errors.append(f"{n_residuals} residual elements for {n_unknowns} unknowns "
                          f"(derivatives and algebraic variables){label}")
        for n in graph.node:
            if n.domain == LS_DOMAIN and n.op_type == "Interp1" and len(n.input) == 3 \
                    and n.input[1] in points[0] and n.input[2] in points[0] and at_start:
                given = {a.name: a.i for a in n.attribute}
                for p in table_problems(points[0][n.input[1]], points[0][n.input[2]],
                                        given.get("interpolation"), given.get("extrapolation")):
                    errors.append(f"Interp1 with the breakpoints '{n.input[1]}', at the start "
                                  f"values: {p}")
        for a in roles.delays:
            tau = float(results[0][a["delayTime"]])
            if tau < 0:
                errors.append(f"the delay time '{a['delayTime']}' is negative at the start "
                              "values")
            if "delayMax" in a and tau > float(results[0][a["delayMax"]]):
                errors.append(f"the delay time '{a['delayTime']}' is larger than the largest "
                              f"delay '{a['delayMax']}' at the start values")


def count_unknowns(binding, graph, roles, variables, errors):
    """The number of residual elements is the number of unknowns, for the start values
    of the structural parameters. None if a shape is open: then the evaluation counts."""
    sizes = sizes_to_try(binding, variables)
    by_name = {name: (sizes[0] if sizes else {}).get(vr) for name, vr in
               binding.dimensions.items()}
    n_residuals = 0
    for o in graph.output:
        if roles.of.get(o.name, (None, None))[0] != "Residual":
            continue
        dims = [by_name.get(d) if isinstance(d, str) else d for d in tensor_dims(o) or [None]]
        if None in dims:
            return
        n_residuals += int(np.prod(dims))
    shapes = [variables[vr].shape(variables) for vr in roles.unknowns]
    if None in shapes:
        return
    n_unknowns = sum(int(np.prod(s)) for s in shapes)
    if n_residuals != n_unknowns:
        errors.append(f"{n_residuals} residual elements for {n_unknowns} unknowns "
                      "(derivatives and algebraic variables)")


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


def check(folder, legacy=False, evaluation=True):
    """Returns the lists of errors and warnings for an unpacked FMU."""
    errors, warnings = [], []
    folder = Path(folder)
    ls_dir = LEGACY_DIR if legacy else LS_DIR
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
    binding = read_manifest(manifest, errors, legacy=legacy)
    check_graph(model, errors)
    if legacy:
        binding = binding_from_names(model.graph, variables, errors)
    elif binding is None:
        errors.append("fmi-ls-manifest.xml: no <Inputs> and <Outputs>")
        return errors, warnings
    roles = check_binding(binding, model.graph, variables, errors)
    count_unknowns(binding, model.graph, roles, variables, errors)
    if evaluation and not errors:
        # an operation outside its domain gives NaN or an infinity, without a message
        with np.errstate(all="ignore"):
            evaluate(model, binding, roles, variables, errors, warnings)
    return errors, warnings


def main(arguments):
    options = {a for a in arguments if a.startswith("--")}
    targets = [a for a in arguments if not a.startswith("--")]
    if not targets or options - {"--legacy", "--no-evaluation"}:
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
            errors, warnings = check(folder, "--legacy" in options,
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
