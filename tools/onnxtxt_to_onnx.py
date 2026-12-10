#!/usr/bin/env python3
"""Write model.onnx next to each model.onnxtxt (ONNX's textual syntax) below the
given folders. With --check, write nothing and fail if a model.onnx differs from
its model.onnxtxt.

The textual syntax has no hyphen in the domain of a node. A node of the domain
com.yacoda.fmi-ls-onnx is written with underscores, com.yacoda.fmi_ls_onnx.Der,
and gets its domain here. A model that uses Atan2 or Interp1 without a function
of that name gets the reference body of the operator (functions/*.onnxtxt).

Usage: onnxtxt_to_onnx.py [--check] folder...
"""
import sys
from pathlib import Path

import onnx

from reference_functions import SIGNATURES, reference_function

LS_DOMAIN = "com.yacoda.fmi-ls-onnx"


def read(text):
    model = onnx.parser.parse_model(text)
    used = set()
    for node in model.graph.node:
        if node.domain == LS_DOMAIN.replace("-", "_"):
            node.domain = LS_DOMAIN
        if node.domain == LS_DOMAIN and node.op_type in SIGNATURES:
            used.add(node.op_type)
    for name in sorted(used - {f.name for f in model.functions if f.domain == LS_DOMAIN}):
        model.functions.append(reference_function(name))
    return model


if __name__ == "__main__":
    check = "--check" in sys.argv[1:]
    stale = False
    for folder in (a for a in sys.argv[1:] if a != "--check"):
        for text in sorted(Path(folder).rglob("model.onnxtxt")):
            model = read(text.read_text())
            onnx.checker.check_model(model, full_check=True)
            binary = text.with_suffix(".onnx")
            if not check:
                onnx.save(model, str(binary))
                print(f"Wrote {binary}")
            elif not binary.exists() or onnx.load(str(binary)) != model:
                print(f"{binary} differs from {text.name}")
                stale = True
    sys.exit(1 if stale else 0)
