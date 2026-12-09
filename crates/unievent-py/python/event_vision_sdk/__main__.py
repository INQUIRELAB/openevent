import argparse
import json
import signal
import sys


_EXPERIMENT = "experiment DATASET [--epochs N] [--out DIR] ...\n  Train a detector on a dataset and score it on the test split; experiment --help lists the options"


def _native_cli(argv):
    from . import _native
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    code = _native._cli(argv, [sys.executable, "-m", "event_vision_sdk"])
    if not argv or argv == ["--help"]:
        from ._audit import HELP
        print(_EXPERIMENT, HELP, sep="\n", file=sys.stderr if code else sys.stdout)
    sys.exit(code)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    from ._audit import COMMANDS
    if argv[:1] and argv[0] in COMMANDS:
        from ._audit import run
        sys.exit(run(argv))
    if argv[:1] != ["experiment"]:
        _native_cli(argv)
    parser = argparse.ArgumentParser(prog="event-vision-sdk")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("experiment", help="train a detector on a dataset and score it on the test split")
    run.add_argument("dataset", help="a dataset name (fred, gen1, 1mpx, etram), a folder with train/ and test/, or replay:<file>")
    for flag, kind in (("epochs", int), ("batch-size", int), ("every", int), ("test-every", int), ("downsample", int), ("workers", int), ("parts", int),
                       ("backbone", str), ("out", str), ("device", str), ("cache", str), ("labels", str), ("test", str), ("window-us", int), ("representation", str)):
        run.add_argument(f"--{flag}", type=kind, default=argparse.SUPPRESS)
    run.add_argument("--live", action="store_true", default=argparse.SUPPRESS)
    args = vars(parser.parse_args(argv))
    args.pop("command")
    try:
        from . import models
    except ImportError as e:
        sys.exit(f"event_vision_sdk: experiment needs {e.name}; run: pip install \"event-vision-sdk[train]\"")
    try:
        result = models.experiment(args.pop("dataset"), **args)
    except (ValueError, FileNotFoundError, OSError) as e:
        sys.exit(f"event_vision_sdk: {e}")
    print(json.dumps(result, indent=1, default=str))


if __name__ == "__main__":
    main()
