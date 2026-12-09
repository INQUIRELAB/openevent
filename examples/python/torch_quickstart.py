"""Run from a checkout: python examples/python/torch_quickstart.py.

Install event-vision-sdk[torch] first. The default input is the small, real AEDAT4 gate
fixture. Its path is repeated eight times to show one full DataLoader batch
without downloading a recording. Supply another recording as the first argument.
Column tensors are copies: in-place operations never change the events.
"""
import argparse
import gc
from pathlib import Path

import numpy as np
import torch
import event_vision_sdk as evs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=(
        Path(__file__).resolve().parents[2]
        / "crates/unievent-aedat/fixtures/sample_small.aedat4"
    ))
    parser.add_argument("--workers", type=int, default=4,
                        help="DataLoader processes (default: 4; use 0 for a quick smoke test)")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    torch.set_num_threads(1)

    reader = evs.open(str(args.path))
    events = reader.read()
    event_count = len(events)
    if event_count == 0:
        raise ValueError("choose a recording containing at least one event")
    expected, tensors = {}, {}
    for name in ("x", "y", "p", "t"):
        column = getattr(events, name)
        array = np.asarray(column)
        expected[name] = array.copy()
        tensor = torch.from_dlpack(column)
        assert tensor.data_ptr() != array.__array_interface__["data"][0], "column shared"
        np.testing.assert_array_equal(tensor.numpy(), expected[name])
        tensors[name] = tensor
    # The tensors hold their own copies of the event storage.
    del column, array, tensor, events, reader
    gc.collect()
    for name, tensor in tensors.items():
        np.testing.assert_array_equal(tensor.numpy(), expected[name])
    print(f"events={event_count} columns={len(tensors)} copied=True alive=True")

    files = [str(args.path)] * 8
    dataset = evs.torch.EventDataset(
        files, window_us=50_000, transform=evs.repr.voxel(bins=5),
    )
    loader_options = {"multiprocessing_context": "spawn"} if args.workers else {}
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=8, num_workers=args.workers, **loader_options,
    )
    batch = next(iter(loader))
    assert isinstance(batch["data"], torch.Tensor)
    assert batch["data"].shape[0] == len(batch["ledger"])
    for encoded in batch["ledger"]:
        assert isinstance(evs.Ledger.from_json(encoded), evs.Ledger)
    print(f"batch={tuple(batch['data'].shape)} samples={len(dataset)} ledgers={len(batch['ledger'])}")

    stream = evs.torch.IterableEventDataset([str(args.path)], n_events=1)
    iterable_events = 0
    ledger_attached = True
    for sample in stream:
        iterable_events += sample["event_count"]
        ledger_attached &= isinstance(evs.Ledger.from_json(sample["ledger"]), evs.Ledger)
        assert sample["ledger_scope"] in ("file", "cumulative")
    assert iterable_events == event_count and ledger_attached
    print(f"iterable_events={iterable_events} ledger={ledger_attached}")


if __name__ == "__main__":
    main()  # Required when DataLoader starts workers with spawn.
