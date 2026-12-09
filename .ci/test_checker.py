"""The examples pass the checker, and the checker finds violations of the specification."""
import shutil
import sys
from pathlib import Path

import onnx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from check_ls_onnx import LEGACY_DIR, LEGACY_NAME, LS_DIR, check  # noqa: E402

EXAMPLES = sorted(p.name for p in (ROOT / "examples").iterdir() if p.is_dir())


@pytest.mark.parametrize("example", EXAMPLES)
def test_example(example):
    errors, warnings = check(ROOT / "examples" / example)
    assert errors == []
    assert warnings == []


def changed(tmp_path, example, file, old, new):
    """A copy of an example with a text replaced in one of its XML files."""
    folder = tmp_path / example
    shutil.copytree(ROOT / "examples" / example, folder)
    path = folder / file
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))
    return folder


def changed_graph(tmp_path, example, old, new):
    """A copy of an example with a text replaced in the text of its graph."""
    folder = tmp_path / example
    shutil.copytree(ROOT / "examples" / example, folder)
    text = (folder / LS_DIR / "model.onnxtxt").read_text()
    assert old in text
    onnx.save(onnx.parser.parse_model(text.replace(old, new)), str(folder / LS_DIR / "model.onnx"))
    return folder


MANIFEST = LS_DIR + "/fmi-ls-manifest.xml"


@pytest.mark.parametrize("example, file, old, new, message", [
    # the attribute of a neighbour: the value reference no longer fits the name
    ("Tank", MANIFEST, '<Max tensor="max[4]" valueReference="5"/>',
     '<Max tensor="max[4]" valueReference="6"/>', "should be named 'max[5]'"),
    ("Tank", MANIFEST, '<Variable tensor="q" valueReference="7"/>', "", "is not in <Inputs>"),
    ("Tank", MANIFEST, '<Residual tensor="eq[1]"/>', "", "is not in <Outputs>"),
    ("Tank", MANIFEST, 'valueReference="7"', 'valueReference="70"', "no variable has"),
    ("Tank", MANIFEST, '<Start tensor="start[1]" valueReference="2"/>',
     '<Residual tensor="start[1]"/>', "without <Start>"),
    ("Tank", MANIFEST, 'fmi-ls-version="0.1.0"', 'fmi-ls-version="0.2.0"',
     "knows version 0.1"),
    ("Tank", "modelDescription.xml", 'causality="calculatedParameter"', 'causality="parameter"',
     "requires the causality calculatedParameter"),
    ("Tank", "modelDescription.xml", ' derivative="5"', "", "residual elements for"),
    ("Arrays", "modelDescription.xml",
     'derivative="3">\n            <Dimension start="2"/>', 'derivative="3">',
     "has the dimensions"),
    ("Arrays", MANIFEST, '<Nominal tensor="nominal[2]" valueReference="3"/>',
     '<Nominal tensor="nominal[2]" valueReference="4"/>', "has the dimensions"),
    ("DelayedFeedback", MANIFEST, 'delayTime="delay_time[0]"', 'delayTime="eq[1]"',
     "is named twice"),
    ("DelayedFeedback", MANIFEST, '<Time tensor="time"/>', "", "is not in <Inputs>"),
])
def test_violation(tmp_path, example, file, old, new, message):
    errors, _ = check(changed(tmp_path, example, file, old, new))
    assert any(message in e for e in errors), errors


@pytest.mark.parametrize("example, old, new, message", [
    ("Tank", '"n9" = Sqrt ("n8")', '"n9" = Erf ("n8")', "operator Erf"),
    ("Tank", '"max[4]" = Identity ("hmax")', '"max[4]" = Identity ("h")',
     "can depend on parameters only"),
    ("Tank", '"start[1]" = Identity ("n12")', '"start[1]" = Identity ("hmax")',
     "depends on itself"),
    ("Tank", 'opset_import: ["" : 18]', 'opset_import: ["" : 17]', "operator set 17"),
    ("Tank", 'double "max[4]")', 'double[1] "max[4]")', "not a valid ONNX model"),
    ("Tank", 'double "u"', 'float "u"', "data type FLOAT"),
    ("Arrays", "double[2,2] \"A\"", "double[\"n\",2] \"A\"", "no static shape"),
    ("Arrays", '"nominal[2]" = Identity ("b")', '"nominal[2]" = Neg ("b")', "not positive"),
])
def test_graph_violation(tmp_path, example, old, new, message):
    errors, _ = check(changed_graph(tmp_path, example, old, new))
    assert any(message in e for e in errors), errors


def test_position_of_attribute(tmp_path):
    """An attribute named by a position that does not count every input of the graph."""
    folder = changed_graph(tmp_path, "Tank", '"max[4]"', '"max[3]"')
    path = folder / MANIFEST
    path.write_text(path.read_text().replace('tensor="max[4]"', 'tensor="max[3]"'))
    errors, _ = check(folder)
    assert any("should be named 'max[4]'" in e for e in errors), errors


def test_legacy_form(tmp_path):
    """The directory under the legacy name is not this layered standard; with
    names_only the binding of a legacy folder is derived from the names."""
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
    errors, _ = check(folder, names_only=True)
    assert errors == []
