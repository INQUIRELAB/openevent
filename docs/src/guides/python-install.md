# Installing the Python package

The `unievent-py` crate provides Python bindings for the SDK. It exposes
file readers, filtering, representations and archive operations as a
native extension module. The package is named `event-vision-sdk`.

## Requirements

- Python 3.9 or later.
- NumPy 1.23 or later (`numpy>=1.23`). pip installs it automatically.
- Linux for hardware capture. The package metadata lists Linux, macOS and
  Windows classifiers (`Operating System :: POSIX :: Linux`, `MacOS`,
  `Microsoft :: Windows`); live V4L2 camera capture requires Linux.
  On other systems `event_vision_sdk.live` imports and exposes `replay` and
  `available`, but `Camera()` raises `NotImplementedError`.
- A Rust toolchain, to build from source. The workspace declares Rust 1.91 as
  its minimum (`rust-version` in `Cargo.toml`).

## Install from a wheel

A wheel is a pre-built package. One wheel per platform serves CPython 3.9
and every later version, so the file name carries `cp39-abi3`, for example
`event_vision_sdk-1.0.0-cp39-abi3-manylinux_2_28_x86_64.whl`.

```bash
pip install event_vision_sdk-*.whl
```

## Build from source

The package builds with `maturin`, a tool that packages Rust code as a Python
module. `pyproject.toml` names it as the build backend, so pip fetches it on
its own. Run these commands from the repository root:

```bash
pip install ./crates/unievent-py
```

The build needs the whole repository checkout, because the extension depends
on the SDK's other crates by path.

To build a wheel you can copy to other machines:

```bash
pip install maturin
maturin build --release -m crates/unievent-py/Cargo.toml
```

For development, activate a virtual environment, then build the extension
and install it into that environment:

```bash
pip install maturin
maturin develop --release -m crates/unievent-py/Cargo.toml
```

Run the last command again after you change the Rust code.

## Verify

```python
import event_vision_sdk
print(event_vision_sdk.__version__)
```

`__version__` is the workspace version, `1.0.0`. pip lists the same
release as `1.0.0`.

## Virtual environment

A virtual environment is recommended to avoid conflicts:

```bash
python -m venv .venv
source .venv/bin/activate
pip install event_vision_sdk-*.whl
```

## Dependencies

The Rust crates are compiled into the extension module, so the only runtime
dependency is NumPy 1.23 or later. The module releases the GIL during
decoding, so other threads can run while events are being read.

## PyTorch for training

`event_vision_sdk.datasets`, `event_vision_sdk.models` and `event_vision_sdk.metrics` need PyTorch, torchvision, `torchmetrics` and
`pycocotools`. The `train` extra installs all of them with the wheel, so one command gives a working detector recipe:

```bash
pip install "$(ls event_vision_sdk-*.whl)[train]"
```

On Linux, plain pip fetches the CUDA build of PyTorch with NVIDIA's GPU libraries. Without an NVIDIA GPU, install the
CPU build first from PyTorch's index, then the extra:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "$(ls event_vision_sdk-*.whl)[train]"
```

`openevent.models.fit` prints the device it trains on before the first epoch, so a CPU run is visible at once.

One command then trains a detector and scores it on the test split, fetching the dataset first when its publisher
serves it without a form:

```bash
python -m event_vision_sdk experiment fred
```

The same call is `openevent.models.experiment("fred")`. `gen1`, `1mpx` and `etram` come through their publishers' forms, so the
command names the form and the folder to put them in. A folder with `train/` and `test/` also works.
