Random changes to events for training (data augmentation). Each transform takes events and returns new events; the
input is not changed. Pass one, or several in a `Compose`, as a dataset's `transform`.

| Transform | Default | What it does |
|---|---|---|
| `FlipX(p=0.5)` | `p=0.5` | with probability `p`, mirrors the events left to right |
| `FlipY(p=0.5)` | `p=0.5` | with probability `p`, mirrors them top to bottom |
| `PolarityFlip(p=0.5)` | `p=0.5` | with probability `p`, swaps ON and OFF |
| `Crop(size)` | required | keeps a randomly placed `(width, height)` region and shifts it to the origin; the result has that sensor size. Larger than the sensor is an error |
| `TimeShift(max_us)` | required | adds one random offset between `-max_us` and `+max_us` microseconds to every timestamp |
| `Drop(rate)` | required | removes each event independently with probability `rate` (0 to 1) |
| `Denoise(dt_us=10000, support=1)` | | removes events with fewer than `support` (1 to 8) neighbours in the surrounding 3 x 3 pixels within the last `dt_us` microseconds |

`TimeShift` and `Denoise` need timestamps in microseconds.

**Calling a transform**: `t(events, *, seed=0, geometry=None, ledger=None)`. The same `seed` gives the same result.
`geometry=(width, height)` is needed only for events that do not carry a sensor size. Events removed by `Crop`,
`Drop` or `Denoise` are written into the result's loss ledger, and into `ledger` when you pass one, so a training
sample still says what was taken out.

**`Compose(transforms, *, seed=0)`** applies them in order. Each call without `seed=` draws a fresh seed from the
starting `seed` and a call counter, so successive samples get different changes and a rerun with the same starting
seed repeats them. `report` lists how many events each step removed on the last call.
