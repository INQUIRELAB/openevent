import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tonic.transforms as T
import event_vision_sdk as evs

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "gallery")


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=80, bbox_inches="tight")
    plt.close(fig)
    print(f"{name} {os.path.getsize(path) // 1024} KB")


def panels(images, titles, cmap, name, symmetric=False):
    fig, axes = plt.subplots(1, len(images), figsize=(2.6 * len(images), 2.4))
    for ax, img, title in zip(np.atleast_1d(axes), images, titles):
        nz = np.abs(img)[img != 0]
        lim = float(np.percentile(nz, 99.5)) if nz.size else 1.0
        ax.imshow(img, cmap=cmap, vmin=-lim if symmetric else 0, vmax=lim, interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    save(fig, name)


def main(raw, nmnist):
    os.makedirs(OUT, exist_ok=True)
    ev = evs.read(raw)
    counts = evs.repr.count_image(ev)
    panels([counts[0], counts[1]], ["OFF events", "ON events"], "magma", "count_image.png")
    vox = evs.repr.voxel_grid(ev, bins=5)
    panels(list(vox[::2]), [f"voxel bin {i}" for i in range(0, len(vox), 2)], "RdBu_r", "voxel_grid.png", symmetric=True)
    surf = np.asarray(evs.repr.time_surface(ev, geometry=ev.geometry))
    surf = surf.reshape(-1, *surf.shape[-2:])
    panels(list(surf[:2]), ["time surface OFF", "time surface ON"][:len(surf)], "viridis", "time_surface.png")
    digit = evs.read(nmnist, format="nmnist")
    frames = evs.tonic.Apply(T.ToFrame(sensor_size=evs.tonic.sensor_size(digit), n_time_bins=3))(digit)
    panels([f[1].astype(float) - f[0] for f in frames], [f"Tonic frame {i}" for i in range(len(frames))], "RdBu_r", "tonic_frames.png", symmetric=True)


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2]))
