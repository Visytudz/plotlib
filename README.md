# plotlib

- [`plotlib/`](plotlib/) contains the plotting backend.
- [`notebooks/`](notebooks/) contains Jupyter notebooks that show how to use it.

## Setup with uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run the following command from the repository root:

```sh
uv sync --locked
```

This creates a Python 3.12 environment in `.venv/` and installs plotlib and the dependencies pinned in `uv.lock`, including `ipykernel`.

To run a demo, open a notebook in VS Code and select the Python interpreter from `.venv/` as the notebook kernel.
