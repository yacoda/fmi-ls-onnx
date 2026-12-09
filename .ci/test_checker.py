"""The examples pass the checker, and the checker finds violations of the specification."""
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnx.reference
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from check_ls_onnx import LEGACY_DIR, LEGACY_NAME, LS_DIR, check  # noqa: E402
from expand_der import derivatives_of, expand_der  # noqa: E402
from onnxtxt_to_onnx import read  # noqa: E402

EXAMPLES = sorted(p.name for p in (ROOT / "examples").iterdir() if p.is_dir())
MANIFEST = LS_DIR + "/fmi-ls-manifest.xml"
MODEL_DESCRIPTION = "modelDescription.xml"
GRAPH = LS_DIR + "/model.onnxtxt"


@pytest.mark.parametrize("example", EXAMPLES)
def test_example(example):
    errors, warnings = check(ROOT / "examples" / example)
    assert errors == []
    assert warnings == []


def changed(tmp_path, example, file, old, new):
    """A copy of an example with a text replaced in one of its files."""
    folder = tmp_path / example
    shutil.copytree(ROOT / "examples" / example, folder)
    path = folder / file
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))
    if file == GRAPH:
        onnx.save(read(path.read_text()), str(folder / LS_DIR / "model.onnx"))
    return folder


@pytest.mark.parametrize("example, file, old, new, message", [
    # every input and output of the graph is bound
    ("Tank", MANIFEST, '<Variable tensor="q" valueReference="7"/>', "", "is not in <Inputs>"),
    ("Tank", MANIFEST, '<Residual tensor="eq[0]"/>', "", "is not in <Outputs>"),
    ("DelayedFeedback", MANIFEST, '<Time tensor="time"/>', "", "is not in <Inputs>"),
    ("Tank", MANIFEST, 'tensor="q"', 'tensor="outflow"', "which is not a graph input"),
    # value references
    ("Tank", MANIFEST, 'tensor="q" valueReference="7"', 'tensor="q" valueReference="70"',
     "no variable has"),
    ("Tank", MANIFEST, '<Residual tensor="eq[0]"/>', '<Max tensor="eq[0]" valueReference="5"/>',
     "is given twice"),
    ("Arrays", MANIFEST, '<Nominal tensor="nominal[2]" valueReference="3"/>',
     '<Nominal tensor="nominal[2]" valueReference="4"/>', "has the dimensions"),
    ("Tank", MANIFEST, 'fmi-ls-version="0.2.0"', 'fmi-ls-version="0.3.0"', "knows version 0.2"),
    # Value is for calculated parameters, Start for the other variables
    ("Tank", MANIFEST, '<Value tensor="start[1]" valueReference="2"/>',
     '<Start tensor="start[1]" valueReference="2"/>', "causality local or output"),
    ("Tank", MANIFEST, '<Value tensor="start[1]" valueReference="2"/>',
     '<Start tensor="start[1]" valueReference="2"/>', "without <Value>"),
    ("Initialization", MANIFEST, '<Start tensor="start[4]" valueReference="5"/>',
     '<Value tensor="start[4]" valueReference="5"/>', "causality calculatedParameter"),
    ("Initialization", MANIFEST, '<Start tensor="start[4]" valueReference="5"/>',
     '<Start tensor="start[4]" valueReference="4"/>', 'initial="exact"'),
    ("Tank", MODEL_DESCRIPTION, 'causality="calculatedParameter"', 'causality="parameter"',
     "requires the causality calculatedParameter"),
    # derivatives and the number of unknowns
    ("Tank", MODEL_DESCRIPTION, ' derivative="5"', "", "residual elements for"),
    ("Arrays", MODEL_DESCRIPTION,
     'derivative="3">\n            <Dimension start="2"/>', 'derivative="3">',
     "has the dimensions"),
    # delays
    ("DelayedFeedback", MANIFEST, 'delayTime="delay_time[0]"', 'delayTime="eq[1]"',
     "is named twice"),
    ("DelayedFeedback", MANIFEST, ' delayMax="delay_max[0]"', "", "is not in <Outputs>"),
    ("DelayedFeedback", GRAPH, '"delay_max[0]" = Identity ("tau")',
     '"delay_max[0]" = Identity ("x")', "can depend on parameters only"),
    ("DelayedFeedback", GRAPH, '"delay_max[0]" = Identity ("tau")',
     '"delay_max[0]" = Div ("tau", "const_2.0")', "larger than the largest delay"),
    # a residual solved for a variable
    ("Tank", MANIFEST, 'solvedFor="7"', 'solvedFor="5"', "is not an unknown"),
    ("Tank", MANIFEST, 'solvedFor="7"', 'solvedFor="1"', "is not an unknown"),
    ("Tank", MANIFEST, '<Residual tensor="eq[0]"/>', '<Residual tensor="eq[0]" solvedFor="8"/>',
     "minus an expression without it"),
    ("Tank", MANIFEST, '<Residual tensor="eq[0]"/>', '<Residual tensor="eq[0]" solvedFor="7"/>',
     "another residual is solved for the same variable"),
    ("Arrays", MANIFEST, '<Residual tensor="eq[0]"/>', '<Residual tensor="eq[0]" solvedFor="5"/>',
     "has not the shape of the variable"),
    # Der
    ("SaturatingInductor", MODEL_DESCRIPTION, ' derivative="5"', "",
     "no graph input is bound to the derivative"),
    ("SaturatingInductor", GRAPH, '"com.yacoda.fmi-ls-onnx" : 1', '"com.yacoda.fmi-ls-onnx" : 2',
     "operator set 2 of the domain"),
    ("SaturatingInductor", GRAPH, "fmi_ls_onnx.Der", "fmi_ls_onnx.Integral", "has no operator"),
    ("SaturatingInductor", GRAPH, ', "com.yacoda.fmi-ls-onnx" : 1', "", "not a valid ONNX model"),
    # symbolic dimensions
    ("Rod", MANIFEST, '<Dimension name="n" valueReference="1"/>',
     '<Dimension name="m" valueReference="1"/>', "is not in <Dimensions>"),
    ("Rod", MANIFEST, '<Dimension name="n" valueReference="1"/>',
     '<Dimension name="n" valueReference="2"/>', "not a structural parameter of type UInt64"),
    ("Rod", MODEL_DESCRIPTION, '<Dimension valueReference="1"/>', '<Dimension start="3"/>',
     "has the dimensions"),
    ("Rod", GRAPH, 'double[?] "eq[0]"', 'double[1] "eq[0]"', "with the sizes"),
    ("Rod", GRAPH, 'double["n"] "T"', 'double[?] "T"', "has the dimensions"),
    ("Arrays", GRAPH, 'double[2,2] "A"', 'double["n",2] "A"', "is not in <Dimensions>"),
    # the ONNX model
    ("Tank", GRAPH, '"n9" = Sqrt ("n8")', '"n9" = Erf ("n8")', "operator Erf"),
    ("Tank", GRAPH, '"max[4]" = Identity ("hmax")', '"max[4]" = Identity ("h")',
     "can depend on parameters only"),
    ("Tank", GRAPH, '"start[1]" = Identity ("n12")', '"start[1]" = Identity ("hmax")',
     "depends on itself"),
    ("Tank", GRAPH, 'opset_import: ["" : 18]', 'opset_import: ["" : 17]', "operator set 17"),
    ("Tank", GRAPH, 'double "max[4]")', 'double[1] "max[4]")', "not a valid ONNX model"),
    ("Tank", GRAPH, 'double "u"', 'float "u"', "data type FLOAT"),
    ("Arrays", GRAPH, '"nominal[2]" = Identity ("b")', '"nominal[2]" = Neg ("b")',
     "not positive"),
])
def test_violation(tmp_path, example, file, old, new, message):
    errors, _ = check(changed(tmp_path, example, file, old, new))
    assert any(message in e for e in errors), errors


def test_free_names(tmp_path):
    """The names of the tensors have no meaning: an example passes with other names."""
    folder = tmp_path / "Tank"
    shutil.copytree(ROOT / "examples" / "Tank", folder)
    for file in (MANIFEST, GRAPH):
        text = (folder / file).read_text()
        for old, new in (('"max[4]"', '"start[0]"'), ('"eq[1]"', '"time"'), ('"h"', '"eq[7]"')):
            assert old in text
            text = text.replace(old, new)
        (folder / file).write_text(text)
    onnx.save(read((folder / GRAPH).read_text()), str(folder / LS_DIR / "model.onnx"))
    assert check(folder) == ([], [])


def test_der_is_the_time_derivative():
    """The expansion of Der against a central difference along a solution."""
    folder = ROOT / "examples" / "SaturatingInductor"
    model = onnx.load(str(folder / LS_DIR / "model.onnx"))
    expanded = onnx.reference.ReferenceEvaluator(
        expand_der(model, derivatives_of(folder, LS_DIR)))
    # the same graph with the flux in place of its derivative: flux - (u - R*i)
    flux = read((folder / GRAPH).read_text().replace("com.yacoda.fmi_ls_onnx.Der", "Identity"))
    flux = onnx.reference.ReferenceEvaluator(flux)
    point = {"L0": 0.2, "a": 0.5, "R": 2.0, "u": 1.0, "i": 0.7, "der(i)": 1.3}
    point = {k: np.float64(v) for k, v in point.items()}

    def moved(h):
        return {**point, "i": np.float64(point["i"] + h * point["der(i)"])}

    h = 1e-6
    difference = (flux.run(None, moved(h))[0] - flux.run(None, moved(-h))[0]) / (2 * h)
    # d/dt (flux - (u - R*i)) = Der(flux) + R*der(i), and the residual is Der(flux) - (u - R*i)
    R, u, i, der_i = (point[k] for k in ("R", "u", "i", "der(i)"))
    der_flux = expanded.run(None, point)[0] + (u - R * i)
    assert np.isclose(der_flux + R * der_i, difference, rtol=1e-8)


def test_legacy_form(tmp_path):
    """The directory under the legacy name is not this layered standard; in the
    legacy mode the binding is derived from the names."""
    folder = tmp_path / "Tank"
    shutil.copytree(ROOT / "examples" / "Tank", folder)
    legacy = folder / LEGACY_DIR
    (folder / LS_DIR).rename(legacy)
    errors, _ = check(folder)
    assert any("is missing" in e for e in errors), errors
    (legacy / "fmi-ls-manifest.xml").write_text(
        '<fmiLayeredStandardManifest xmlns:fmi-ls="http://fmi-standard.org/fmi-ls-manifest" '
        f'fmi-ls:fmi-ls-name="{LEGACY_NAME}" fmi-ls:fmi-ls-version="1.0.0" '
        'fmi-ls:fmi-ls-description="Layered standard for ONNX-serialized symbolic expressions '
        'in FMU"/>')
    errors, _ = check(folder, legacy=True)
    assert errors == []
