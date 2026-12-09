#!/usr/bin/env python3
"""Write model.onnx next to each model.onnxtxt (ONNX's textual syntax) below the
given folders. With --check, write nothing and fail if a model.onnx differs from
its model.onnxtxt.

Usage: onnxtxt_to_onnx.py [--check] folder...
"""
import sys
from pathlib import Path

import onnx

check = "--check" in sys.argv[1:]
stale = False
for folder in (a for a in sys.argv[1:] if a != "--check"):
    for text in sorted(Path(folder).rglob("model.onnxtxt")):
        model = onnx.parser.parse_model(text.read_text())
        onnx.checker.check_model(model, full_check=True)
        binary = text.with_suffix(".onnx")
        if not check:
            onnx.save(model, str(binary))
            print(f"Wrote {binary}")
        elif not binary.exists() or onnx.load(str(binary)) != model:
            print(f"{binary} differs from {text.name}")
            stale = True
sys.exit(1 if stale else 0)
