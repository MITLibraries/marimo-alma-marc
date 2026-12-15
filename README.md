# marimo-alma-marc

This repository houses Marimo notebooks that, broadly speaking, work with Alma MARC data.

## Current Notebooks:

| Notebook Path  | Description 
|----------------|-------------
| `tag_export.py` | Notebook to extract full, raw values for a set of MARC tags



## Developing 

The recommended approach for developing a Marimo notebook is to use the Marimo GUI editor:

Because this notebook repository will contain multiple notebooks, it's recommended to launch them like this:

```shell
uv run marimo edit --sandbox --headless --no-token <notebook_path>
```

Or, in some cases a developer has kindly created a Makefile command, e.g.:

```shell
make edit-notebook-tag-export
```

### Dependencies

There are many ways in which [dependencies can be managed](https://docs.marimo.io/guides/package_management/) for a Marimo notebook.  For details on [marimo-launcher](https://github.com/MITLibraries/marimo-launcher) handles and expects dependencies, please [click here](https://github.com/MITLibraries/marimo-launcher?tab=readme-ov-file#notebook-dependencies).

### Testing

Testing is performed on the command line against inlined tests in notebook(s) ([read more here in the Marimo docs](https://docs.marimo.io/guides/testing/pytest/#testing-at-the-command-line)) and any tests discovered in `/tests`.

There are two primary ways to add tests:

1. Create a cell in a notebook and either manually in the `.py` file, or via the cell action menu, **name** the cell to start with a `test_` prefix.
2. Add tests to the standalone `/tests` folder.  This can be helpful for testing code that may live outside of the notebook itself.

To run tests:

```shell
make test
```

Note the use of `*.py` in the Makefile command `test`.  Per this greedy test discovery approach, _any_ function that starts with `test_` will be included in the test suite.  To avoid this behavior `*.py` can be replaced with more granular, specific filepaths.

### Linting

`mypy` type and `ruff` general linting are similar to other python projects, but note the relaxed rules in `pyproject.toml` for Marimo notebook files.  If multiple notebooks are present, they will need to be added here.

```shell
make lint
```

## Running

Often, notebooks are [served as an "app"](https://docs.marimo.io/guides/apps/).  This is the default mode for [marimo-launcher](https://github.com/MITLibraries/marimo-launcher).

```shell
uv run marimo run --sandbox --headless --no-token <notebook_path>
```

## Environment Variables

### Required

Set `TIMDEX_DATASET_LOCATION` to the TIMDEX dataset location in your environment or in a `.env` file in the repository root. If the value is missing or blank, `tag_export.py` displays an error and stops before loading the dataset or analysis controls.

### Optional

```shell
# add optional env vars here...
```