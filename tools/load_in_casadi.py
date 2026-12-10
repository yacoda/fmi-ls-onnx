#!/usr/bin/env python3
"""Import folders in CasADi's DaeBuilder and compare what it reads with the graph:
the residuals, the initial residuals and the attributes given by expressions,
evaluated at random points with the ONNX reference implementation.

CasADi reads the legacy form only: the directory
extra/org.lacemodelica.ls-onnx-serialization, with the binding by the names of
the tensors. Each folder is therefore copied to a temporary folder with the
directory of the layered standard under the legacy name and the Der nodes
replaced by their expansion (expand_der.py); CasADi imports the copy. A folder
is skipped if its tensor names are not those of the legacy form, or if it has
symbolic dimensions: CasADi does not read a dimension that is a structural
parameter.

Usage: load_in_casadi.py folder...

Needs a CasADi with the ONNX import, and the Python packages onnx and numpy.
"""
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import casadi as ca
import numpy as np
import onnx
import onnx.reference

from check_ls_onnx import (ATTRIBUTES, LEGACY_DIR, LS_DIR, binding_from_names, read_manifest,
                           read_variables)
from expand_der import expand_der


def legacy_names(binding, graph, variables):
    """The names say what the manifest says, as far as the legacy form goes."""
    def entries(items):
        return {(e, a["tensor"], a.get("valueReference")) for e, a in items}
    legacy = binding_from_names(graph, variables, [])
    return (entries(binding.inputs) == entries(legacy.inputs)
            and entries(binding.outputs) <= entries(legacy.outputs))


np.seterr(all="ignore")
status = 0
for folder in map(Path, sys.argv[1:]):
    name = folder.resolve().name
    problems = []
    variables = read_variables(ET.parse(folder / "modelDescription.xml").getroot(), problems)
    binding = read_manifest(ET.parse(folder / LS_DIR / "fmi-ls-manifest.xml").getroot(), problems)
    model = onnx.load(str(folder / LS_DIR / "model.onnx"))

    if not legacy_names(binding, model.graph, variables):
        print(f"{name}: skipped, the names of the tensors are not those of the legacy form")
        continue
    if binding.dimensions:
        print(f"{name}: skipped, CasADi does not read a dimension that is a structural "
              "parameter")
        continue

    # What CasADi can read: no Der
    model = expand_der(model, binding.derivatives(variables))
    session = onnx.reference.ReferenceEvaluator(model)

    with tempfile.TemporaryDirectory() as tmp:
        legacy = Path(tmp) / name
        shutil.copytree(folder, legacy)
        (legacy / LS_DIR).rename(legacy / LEGACY_DIR)
        onnx.save(model, str(legacy / LEGACY_DIR / "model.onnx"))
        dae = ca.DaeBuilder(name, str(legacy), {"explicit_equations": False})

    # The CasADi symbol of each graph input, in the order of the graph
    by_tensor = {a["tensor"]: (element, a) for element, a in binding.inputs}
    symbols = []
    for i in model.graph.input:
        element, a = by_tensor[i.name]
        if element == "Time":
            symbols.append(dae.time())
        elif element == "Variable":
            symbols.append(dae.var(variables[a["valueReference"]].name))
        else:
            symbols.append(dae.var(i.name))

    # What CasADi read, in the order of the graph outputs
    expressions = {}
    residuals = {"Residual": list(dae.outputs("alg")), "InitialResidual": []}
    if any(element == "InitialResidual" for element, _ in binding.outputs):
        residuals["InitialResidual"] = list(dae.outputs("ialg"))
    for element, a in binding.outputs:
        if element in residuals:
            if not residuals[element]:
                problems.append(f"{a['tensor']}: not read by CasADi")
                continue
            expressions[a["tensor"]] = residuals[element].pop(0)
        elif element in ATTRIBUTES or element == "Value":
            v = variables[a["valueReference"]].name
            expressions[a["tensor"]] = dae.attribute_expr(
                "start" if element == "Value" else element.lower(), v)
    function = ca.Function("f", symbols, [ca.vec(e) for e in expressions.values()])

    rng = np.random.default_rng(1)
    for _ in range(5):
        point = {i.name: np.asarray(rng.uniform(0.5, 1.5, [d.dim_value for d in
                                                           i.type.tensor_type.shape.dim]))
                 for i in model.graph.input}
        want = dict(zip([o.name for o in model.graph.output], session.run(None, point)))
        # an array variable in CasADi is the column of its elements in row-major order
        got = function(*[point[i.name].reshape(-1) for i in model.graph.input])
        got = [got] if len(expressions) == 1 else got
        for tensor, value in zip(expressions, got):
            value = np.array(value).reshape(-1)
            reference = np.asarray(want[tensor]).reshape(-1)
            if value.shape != reference.shape and value.size % max(reference.size, 1) == 0:
                reference = np.resize(reference, value.shape)
            if value.shape != reference.shape or not np.allclose(value, reference, rtol=1e-12,
                                                                 atol=1e-12):
                problems.append(f"{tensor}: CasADi gives {value}, the graph {reference}")

    for p in problems:
        print(f"{name}: {p}")
    print(f"{name}: {'FAILED' if problems else 'OK'} (x={dae.x()}, z={dae.z()}, p={dae.p()}, "
          f"u={dae.u()}; {len(expressions)} outputs compared at 5 points)")
    status = status or bool(problems)
sys.exit(int(status))
