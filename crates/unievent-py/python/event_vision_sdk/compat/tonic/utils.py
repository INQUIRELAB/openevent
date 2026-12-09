"""Plot helpers with Tonic's signatures (need matplotlib)."""
import numpy as np

from . import transforms

__all__ = ["plot_animation", "plot_event_grid"]


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:
        raise ImportError("Please install the matplotlib package to plot events. This is an optional dependency.") from err
    return plt


def plot_event_grid(events, axis_array=(1, 3), plot_frame_number=False):
    plt = _pyplot()
    width = int(events["x"].max() + 1)
    if "y" not in events.dtype.names:
        frames = transforms.ToFrame(sensor_size=(width, 1, 1), n_time_bins=width * 2)(events)
        plt.imshow(frames.squeeze().T)
        plt.xlabel("Time")
        plt.ylabel("Channels")
        return
    size = (width, int(events["y"].max() + 1), len(np.unique(events["p"])))
    frames = transforms.ToFrame(sensor_size=size, n_time_bins=int(np.prod(axis_array)))(events)
    _, axes = plt.subplots(*axis_array)
    axes = np.asarray(axes).reshape(axis_array)
    for i in range(axis_array[0]):
        for j in range(axis_array[1]):
            k = i * axis_array[1] + j
            axes[i, j].imshow(frames[k][1] - frames[k][0])
            axes[i, j].axis("off")
            if plot_frame_number:
                axes[i, j].title.set_text(str(k))
    plt.tight_layout()
    plt.show()


def plot_animation(frames, figsize=(5, 5)):
    plt = _pyplot()
    from matplotlib import animation
    fig = plt.figure(figsize=figsize)
    if frames.shape[1] == 2:
        rgb = np.zeros((frames.shape[0], 3, *frames.shape[2:]))
        rgb[:, 1:, ...] = frames
        frames = rgb
    if frames.shape[1] in (1, 2, 3):
        frames = np.moveaxis(frames, 1, 3)
    image = plt.imshow(frames[0])
    plt.axis("off")

    def draw(frame):
        image.set_data(frame)
        return image

    anim = animation.FuncAnimation(fig, draw, frames=frames, interval=100)
    plt.show()
    return anim
