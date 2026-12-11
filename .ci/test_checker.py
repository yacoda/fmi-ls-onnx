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
import reference_functions as rf  # noqa: E402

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
    ("Tank", MANIFEST, 'fmi-ls-version="0.3.0"', 'fmi-ls-version="0.4.0"', "knows version 0.3"),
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
    ("SaturatingInductor", GRAPH, '"com.yacoda.fmi-ls-onnx" : 2', '"com.yacoda.fmi-ls-onnx" : 3',
     "operator set 3 of the domain"),
    ("TimeTable", GRAPH, '"com.yacoda.fmi-ls-onnx" : 2', '"com.yacoda.fmi-ls-onnx" : 1',
     "is not in operator set 1 of the domain"),
    ("SaturatingInductor", GRAPH, "fmi_ls_onnx.Der", "fmi_ls_onnx.Integral", "has no operator"),
    ("SaturatingInductor", GRAPH, ', "com.yacoda.fmi-ls-onnx" : 2', "", "not a valid ONNX model"),
    # Atan2 and Interp1
    ("TimeTable", GRAPH, ", extrapolation: int = 2", "", "has the attributes"),
    ("TimeTable", GRAPH, "extrapolation: int = 2", "extrapolation: int = 3",
     "has the attributes"),
    ("TimeTable", GRAPH, "fmi_ls_onnx.Atan2", "fmi_ls_onnx.Atan3", "has no operator Atan3"),
    ("TimeTable", MODEL_DESCRIPTION, 'start="0.0 1.0 1.0 3.0"', 'start="0.0 1.0 0.5 3.0"',
     "the breakpoints do not increase"),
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


@pytest.mark.parametrize("name", sorted(rf.SIGNATURES))
def test_reference_body(name):
    """The reference bodies of Atan2 and Interp1 give the values of the definition:
    np.arctan2, and the interpolation written out in numpy, for every combination
    of the attributes, with repeated breakpoints and points outside the table."""
    assert rf.function_problems(rf.reference_function(name)) == []


@pytest.mark.parametrize("name, old, new", [
    ("Interp1", "beyond = GreaterOrEqual (xp, b_last)", "beyond = Greater (xp, b_last)"),
    ("Interp1", "reached = LessOrEqual (b_low, xp_column)", "reached = Less (b_low, xp_column)"),
    ("Interp1", "whole_turns = Floor (turns)", "whole_turns = Ceil (turns)"),
    ("Interp1", "low_end = Where (linear_outside, line_left, v_first)",
     "low_end = Identity (v_first)"),
    ("Atan2", "x_negative = Or (x_below, x_minus_zero)", "x_negative = Identity (x_below)"),
    ("Atan2", "at_inf = Where (both_inf, quarter_pi, plain)", "at_inf = Identity (plain)"),
])
def test_wrong_body(tmp_path, name, old, new):
    """A model whose body of an operator differs from the definition does not pass."""
    text = (rf.FUNCTIONS / f"{name}.onnxtxt").read_text()
    assert old in text
    folder = tmp_path / "TimeTable"
    shutil.copytree(ROOT / "examples" / "TimeTable", folder)
    path = str(folder / LS_DIR / "model.onnx")
    model = onnx.load(path)
    for function in model.functions:
        if function.name == name:
            function.CopyFrom(onnx.parser.parse_function(text.replace(old, new)))
    onnx.save(model, path)
    errors, _ = check(folder)
    assert any(f"function {name}" in e for e in errors), errors


def test_missing_body(tmp_path):
    folder = tmp_path / "TimeTable"
    shutil.copytree(ROOT / "examples" / "TimeTable", folder)
    path = str(folder / LS_DIR / "model.onnx")
    model = onnx.load(path)
    del model.functions[:]
    onnx.save(model, path)
    errors, _ = check(folder)
    assert any("has no function with its body" in e for e in errors), errors


def test_table_and_atan2_in_the_example():
    """The example through the bodies in its model, against numpy: at breakpoints, at
    the jump, between breakpoints and outside the table on both sides."""
    folder = ROOT / "examples" / "TimeTable"
    session = onnx.reference.ReferenceEvaluator(onnx.load(str(folder / LS_DIR / "model.onnx")))
    tb, tv = np.array([0.0, 1.0, 1.0, 3.0]), np.array([0.0, 1.0, 2.0, 0.0])
    rng = np.random.default_rng(3)
    for time in (-7.5, -3.0, -0.25, 0.0, 0.5, 1.0, 1.75, 3.0, 3.5, 4.0, 10.25):
        x, y = rng.uniform(-2, 2, 2)
        point = {"time": time, "w": 0.5, "x": x, "y": y, "v": 0.0, "bearing": 0.0,
                 "der(x)": 0.0, "der(y)": 0.0}
        point = {k: np.float64(v) for k, v in point.items()}
        with np.errstate(all="ignore"):
            eq = session.run(None, {**point, "tb": tb, "tv": tv})
        # eq[0] = v - interp1(time), eq[3] = bearing - atan2(y, x)
        assert np.isclose(-eq[0], rf.interp1(time, tb, tv, 0, 2), rtol=1e-13, atol=1e-15)
        assert np.isclose(-eq[3], np.arctan2(y, x), rtol=1e-13)
    assert rf.interp1(1.0, tb, tv, 0, 2) == 2.0 and rf.interp1(4.0, tb, tv, 0, 2) == 2.0
    assert rf.interp1(-0.25, tb, tv, 0, 2) == 0.25


def test_der_through_the_function_operators():
    """Der of Interp1 and of Atan2: the expansion through their bodies against a
    central difference."""
    model = read("""<ir_version: 8, opset_import: ["" : 18, "com.yacoda.fmi-ls-onnx" : 2]>
g (double x, double dx, double y, double dy, double[4] b, double[4] v) => (double d1, double d2) {
   f = com.yacoda.fmi_ls_onnx.Interp1 <interpolation: int = 0, extrapolation: int = 1> (x, b, v)
   d1 = com.yacoda.fmi_ls_onnx.Der (f)
   a = com.yacoda.fmi_ls_onnx.Atan2 (y, x)
   d2 = com.yacoda.fmi_ls_onnx.Der (a)
}""")
    derivatives = {"x": "dx", "dx": None, "y": "dy", "dy": None, "b": 0.0, "v": 0.0}
    expanded = onnx.reference.ReferenceEvaluator(expand_der(model, derivatives))
    b, v = np.array([0.0, 1.0, 1.0, 3.0]), np.array([0.5, 1.0, 2.0, -2.5])
    for x in (-1.0, 0.25, 2.0, 4.5):
        y, dx, dy, h = 0.8, 1.3, -0.4, 1e-6
        feeds = {"x": x, "dx": dx, "y": y, "dy": dy}
        with np.errstate(all="ignore"):
            d1, d2 = expanded.run(None, {**{k: np.float64(e) for k, e in feeds.items()},
                                         "b": b, "v": v})
        table = (rf.interp1(x + h * dx, b, v, 0, 1) - rf.interp1(x - h * dx, b, v, 0, 1)) / (2 * h)
        angle = (np.arctan2(y + h * dy, x + h * dx) - np.arctan2(y - h * dy, x - h * dx)) / (2 * h)
        assert np.isclose(d1, table, rtol=1e-7)
        assert np.isclose(d2, angle, rtol=1e-7)
