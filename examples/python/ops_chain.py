import sys
from pathlib import Path

import numpy as np
import torch
import event_vision_sdk as evs


def main():
    default = Path(__file__).resolve().parents[2] / "apps/studio/tests/fixtures/hand_wave2_6chunks.raw"
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    events = evs.read(str(path))
    pipeline = evs.ops.chain([
        evs.ops.denoise_neighbour,
        (evs.ops.crop, dict(x=80, y=80, width=160, height=160)),
        (evs.repr.voxel_grid, dict(bins=5)),
    ])
    grid = torch.from_numpy(pipeline(events))
    print(f"read={len(events)} geometry={tuple(events.geometry)}")
    print(f"kept={len(evs.ops.denoise_neighbour(events))} after denoise_neighbour")
    print(f"tensor={tuple(grid.shape)} dtype={grid.dtype} nonzero={int(grid.count_nonzero())}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    other = pipeline(evs.ops.to_torch(events, device=device), geometry=events.geometry).cpu()
    close = bool((other - grid).abs().le(1e-5 * grid.abs().clamp(min=1.0)).all())
    print(f"tensor path matches={close}")
    assert np.isfinite(grid.numpy()).all()


if __name__ == "__main__":
    main()
