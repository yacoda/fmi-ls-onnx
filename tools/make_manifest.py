#!/usr/bin/env python3
"""Add the directory of this layered standard to a folder in the legacy form
(extra/org.lacemodelica.ls-onnx-serialization, a manifest without content): a
copy of model.onnx, and a manifest with the binding of the graph inputs and
outputs to value references, derived from the tensor names (appendix A of the
specification). The legacy directory is left as it is. The result follows the
specification only if the rest of the folder does: check it.

Usage: make_manifest.py folder...
"""
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import onnx

from check_ls_onnx import (LEGACY_DIR, LS_DIR, binding_from_names, read_variables,
                           write_manifest)

VERSION = "0.2.0"

status = 0
for folder in map(Path, sys.argv[1:]):
    errors = []
    variables = read_variables(ET.parse(folder / "modelDescription.xml").getroot(), errors)
    graph = onnx.load(str(folder / LEGACY_DIR / "model.onnx")).graph
    binding = binding_from_names(graph, variables, errors)
    for e in errors:
        print(f"{folder}: error: {e}")
    if errors:
        status = 1
        continue
    (folder / LS_DIR).mkdir(exist_ok=True)
    shutil.copyfile(folder / LEGACY_DIR / "model.onnx", folder / LS_DIR / "model.onnx")
    (folder / LS_DIR / "fmi-ls-manifest.xml").write_text(write_manifest(binding, VERSION))
    print(f"Wrote {folder / LS_DIR}")
sys.exit(status)
