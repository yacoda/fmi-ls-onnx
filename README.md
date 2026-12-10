# fmi-ls-onnx

A draft of an FMI 3.0 layered standard for the equations of a model in symbolic form, as an ONNX graph.

> This is a draft for discussion. It is not a product of the Modelica Association Project FMI and is not endorsed by it.

An FMU holds a model as compiled code.
An optimizer that builds a problem around the model wants the equations: exact derivatives of any order, sparsity, evaluation at many time points at once.

With this layered standard an FMU carries the equations as an [ONNX](https://onnx.ai/onnx/) graph in its `extra` directory:

```
modelDescription.xml
extra/com.yacoda.fmi-ls-onnx/fmi-ls-manifest.xml
extra/com.yacoda.fmi-ls-onnx/model.onnx
```

The graph evaluates the residuals of the DAE `F(t, x, der(x), z, u, p) = 0`, the residuals of the initial equations, the values of calculated parameters, and the `start`, `min`, `max` and `nominal` of variables where these depend on parameters.
The manifest binds each input and output of the graph to a variable of the `modelDescription.xml` by value reference.
The names of the tensors are free:

```xml
<Inputs>
    <Variable tensor="A" valueReference="1"/>
    <Variable tensor="hmax" valueReference="2"/>
    <Variable tensor="h" valueReference="5"/>
    <Variable tensor="q" valueReference="7"/>
    <Variable tensor="der(h)" valueReference="8"/>
    ...
</Inputs>
<Outputs>
    <Residual tensor="eq[0]"/>
    <Residual tensor="eq[1]" solvedFor="7"/>       <!-- q - k*sqrt(...): an assignment to q -->
    <Value tensor="start[1]" valueReference="2"/>  <!-- hmax = 2*A, a calculated parameter -->
    <Max tensor="max[4]" valueReference="5"/>      <!-- max of h = hmax -->
</Outputs>
```

The graph uses a fixed set of ONNX operators without state, in double precision, and three operators of its own in the domain `com.yacoda.fmi-ls-onnx`: `Der`, the time derivative of an expression, which the importer expands by differentiation, and `Atan2` and `Interp1` (table lookup), which come with a body of standard operators in the model, so that an importer can evaluate them without knowing them.
Array sizes can be symbolic dimensions that the manifest ties to structural parameters.
No function is added to the FMI API and nothing to the `modelDescription.xml`.
The FMU can be a complete FMU, or a folder without binaries for importers that only want the equations.

The specification is [docs/index.adoc](docs/index.adoc).
Its last chapter lists the open questions.

## Existing implementations

The same kind of graph is written by [lacemodelica](https://github.com/yacoda/lacemodelica) (from Base Modelica), by a Rumoca target and by an exporter for ModelingToolkit, and read by CasADi's `DaeBuilder`, in a legacy form: under the directory `extra/org.lacemodelica.ls-onnx-serialization`, with a manifest without content, and with the graph bound to the variables by the names of the tensors.
An appendix of the specification describes the legacy form, and another lists where the implementations differ from the specification.

The tensors of the examples, except `FreeNames`, have the names of the legacy form.
The specification does not ask for this: it is there so that CasADi, which binds by name until it reads the manifest, can import a copy of an example under the legacy directory name.

## Repository structure

- `docs` -- the specification
- `schema` -- the XML schema of the manifest
- `functions` -- the reference bodies of `Atan2` and `Interp1`, in ONNX's textual syntax
- `examples` -- eight small models in extracted form; `model.onnxtxt` is the graph in ONNX's textual syntax, the source of `model.onnx`
  - `Tank`, `Initialization`, `Arrays`, `DelayedFeedback` -- value and attribute outputs, initial residuals, residuals solved for a variable, arrays, a delay
  - `FreeNames` -- tensor names that say nothing about the variables
  - `SaturatingInductor` -- `Der` of an expression
  - `Rod` -- a symbolic dimension tied to a structural parameter
  - `TimeTable` -- `Interp1` with a periodic table that has a jump, and `Atan2`
- `tools/check_ls_onnx.py` -- checks an FMU or a folder against the specification
- `tools/expand_der.py` -- replaces the `Der` nodes of a graph by their expansion
- `tools/reference_functions.py` -- the definition of `Atan2` and `Interp1` in numpy, and the comparison of a body with it
- `tools/make_manifest.py` -- adds the directory of this layered standard, with its manifest, to a folder in the legacy form
- `tools/onnxtxt_to_onnx.py` -- writes `model.onnx` from `model.onnxtxt`
- `tools/load_in_casadi.py` -- imports a folder in CasADi, through a copy in the legacy form, and compares the result with the graph
- `.ci` -- tests of the checker

## Build and test

The checker needs Python with `onnx` and `numpy`:

```bash
pip install onnx numpy pytest
python3 tools/check_ls_onnx.py examples/*
pytest .ci/test_checker.py
```

For a folder in the legacy form:

```bash
python3 tools/check_ls_onnx.py --legacy folder    # check, with the binding from the names
python3 tools/make_manifest.py folder             # add the directory of this layered standard
```

The import in CasADi needs a CasADi with the ONNX import of `DaeBuilder`.
It skips `FreeNames`, whose names CasADi cannot bind, and `Rod`, because CasADi does not read a dimension that is a structural parameter:

```bash
python3 tools/load_in_casadi.py examples/*
```

The specification:

```bash
docker run --rm -v $PWD:/documents/ asciidoctor/docker-asciidoctor \
    asciidoctor --destination-dir /documents/build/docs --failure-level WARN docs/index.adoc
```

## License

The specification is released under [CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), the code and the schema under the 2-Clause BSD License, see [LICENSE.txt](LICENSE.txt).
