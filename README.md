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

The graph evaluates the residuals of the DAE `F(t, x, der(x), z, u, p) = 0`, the residuals of the initial equations, and the `start`, `min`, `max` and `nominal` of variables where these depend on parameters.
The manifest binds each input and output of the graph to a variable of the `modelDescription.xml` by value reference:

```xml
<Inputs>
    <Variable tensor="A" valueReference="1"/>
    <Variable tensor="hmax" valueReference="2"/>
    <Variable tensor="h" valueReference="5"/>
    <Variable tensor="der(h)" valueReference="8"/>
    ...
</Inputs>
<Outputs>
    <Residual tensor="eq[0]"/>
    <Residual tensor="eq[1]"/>
    <Start tensor="start[1]" valueReference="2"/>  <!-- hmax = 2*A, a calculated parameter -->
    <Max tensor="max[4]" valueReference="5"/>      <!-- max of h = hmax -->
</Outputs>
```

The graph uses a fixed set of ONNX operators without state, in double precision.
No function is added to the FMI API and nothing to the `modelDescription.xml`.
The FMU can be a complete FMU, or a folder without binaries for importers that only want the equations.

The specification is [docs/index.adoc](docs/index.adoc).
Its last chapter lists the open questions.

## Existing implementations

The same graph is written by [lacemodelica](https://github.com/yacoda/lacemodelica) (from Base Modelica), by a Rumoca target and by an exporter for ModelingToolkit, and read by CasADi's `DaeBuilder`, in a legacy form: under the directory `extra/org.lacemodelica.ls-onnx-serialization`, with a manifest without content, and with the graph bound to the variables by the names of the tensors.
The specification keeps these names, next to the binding in the manifest, so that a copy of the directory under the legacy name is read by the existing importer.
An appendix of the specification lists where the implementations differ from it.

## Repository structure

- `docs` -- the specification
- `schema` -- the XML schema of the manifest
- `examples` -- four small models in extracted form: `Tank`, `Initialization`, `Arrays`, `DelayedFeedback`; `model.onnxtxt` is the graph in ONNX's textual syntax, the source of `model.onnx`
- `tools/check_ls_onnx.py` -- checks an FMU or a folder against the specification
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
python3 tools/check_ls_onnx.py --names-only folder    # check, with the binding from the names
python3 tools/make_manifest.py folder                 # add the directory of this layered standard
```

The import in CasADi needs a CasADi with the ONNX import of `DaeBuilder`:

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
