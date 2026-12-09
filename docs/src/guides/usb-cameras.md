# USB cameras: setup and doctor

The IDS uEye EVS XCP-E and XLS-E (Sony IMX636, 1280x720, USB id `1409:8e00`)
stream EVT3 over USB 3 through the `unievent-backend-imx636` backend. A host
needs one step before the first capture: on Windows a driver, on Linux a
permission rule. The SDK does that step itself, the first time anything opens
the camera: `event-vision-sdk capture --source imx636`, `event-vision-sdk-studio --source
imx636`, or `event_vision_sdk.usb_preflight()` in Python. When the camera is plugged in
but the host step is missing, it asks once for administrator rights (one sudo
prompt on Linux, one Windows prompt), waits for the camera to come back, and
opens it as you. A camera that is not plugged in, or that another program
holds, never triggers a prompt: you get the reason and the fix instead. If you
decline the prompt, the same process does not ask again and prints the one-line
fix. The same step is available by hand:

```text
event-vision-sdk setup usb        # Linux: one sudo prompt. Windows: one administrator prompt
event-vision-sdk doctor usb       # what is in place, and the exact fix line for what is not
event-vision-sdk setup usb --undo # put back what setup changed
```

Both commands are safe to run again. A second `setup usb` prints
`nothing to do`. `doctor usb` exits 0 when every check passes and 1 otherwise.

## What `setup usb` does

**Windows.** It finds every connected camera by its USB id and binds the
Microsoft WinUSB driver that ships with Windows (`winusb.inf`, model
"WinUsb Device"). This is the route Microsoft documents for a device without
its own driver, done through SetupAPI instead of Device Manager. Nothing of
ours is installed: no INF, no catalog, no certificate. A camera that already
runs on WinUSB is left alone. Setup finds WinUsb Device in the global
class-driver list, so a camera that a vendor driver placed in its own setup
class is handled too, and it never rewrites the device's class. Before it
changes a driver it records the one that was bound (INF name, section,
provider, class) in `%ProgramData%\event-vision-sdk\usb\`. Windows keeps the binding
per USB port, and this camera reports no USB serial number, so a camera moved
to a new port arrives with no driver. `doctor usb` names it as a port move, and
the next capture or Studio start binds it with the same single prompt.

**Linux, Raspberry Pi 5, Jetson Orin Nano.** It writes
`/etc/udev/rules.d/70-event-vision-sdk-usb.rules`, which gives the camera's device
node mode `0660`, group `plugdev`, and the logged-in desktop user access
(`uaccess`). It creates `plugdev` if missing and adds you to it. The same rule
raises the kernel's USB transfer-memory limit (`usbfs_memory_mb`) to 12 MB
when a camera is plugged in, only if it is set lower; the kernel default is
16 MB and 0 means no limit. 12 MB holds four cameras, each with 20 transfers
of 128 KiB in flight. It then reloads udev and re-applies the rule to cameras
already plugged in. Before its first change it records what was there (the old
rule file, the old limit, whether it added you or created the group) in
`/var/lib/event_vision_sdk/usb-setup.record`. A new group membership normally takes
effect at the next login; the CLI and Studio instead restart themselves once
through `sg plugdev` so the first capture works in the same terminal. Python
does this only with `event_vision_sdk.usb_preflight(relaunch=True)`, so an interactive
session is never replaced.

**macOS.** Nothing to do: IOKit opens the camera without a driver step.

## What `doctor usb` checks

| Check | Linux | Windows |
|---|---|---|
| device | the camera is on the bus | the camera is present |
| driver | none needed (usbfs) | WinUSB bound, or which driver is |
| permissions | the rule, the group, the device node, this login | any user may open it, one program at a time |
| transfer memory | `usbfs_memory_mb` against the 12 MB need | no host-wide limit |
| open | the camera opens and its interface is claimed | the same |

## Undo

`event-vision-sdk setup usb --undo` restores what the records say, with one prompt:

- Windows: a camera that had no driver goes back to no driver; a camera that
  had a vendor driver gets that exact package reinstalled from the driver store,
  and the result is checked against the record. When it cannot restore, it says
  exactly why: the camera is not plugged in (the record is kept, so plug it into
  the same port and run undo again), or the vendor package is no longer in the
  driver store (reinstall it with the vendor's installer).
- Linux: the old rule file is written back (or ours removed), the group
  membership and a group setup created are removed, the old transfer-memory
  limit is restored, and udev re-applies the rules.

## Capture and view

```text
event-vision-sdk capture --source imx636 --out lamp10s.raw --secs 10
event-vision-sdk info lamp10s.raw
event-vision-sdk-studio --source imx636
```

`--source imx636:SERIAL` picks one camera when several are connected. Studio
shows the 1280x720 sensor binned 4x4 in its 320x320 view (rows 70 to 249),
with the same live rates and ledger panel as the GenX320. Motion clips and the
replay buffer stay with the GenX320 for now; record the IMX636 with
`event-vision-sdk capture`.

## Why not Zadig, libwdi or an INF of our own

- Zadig is a separate manual tool. Its engine, libwdi (LGPL-3.0, C), signs a
  generated driver package with a certificate it creates and installs into the
  machine's Trusted Root and Trusted Publisher stores.
- An INF of our own needs a signed catalog to install on 64-bit Windows, so it
  needs a Microsoft-signed release before it helps anyone.
- Automatic WinUSB binding through Microsoft OS descriptors needs the camera's
  firmware to report `WINUSB`. This camera's firmware does not: it arrives
  with no driver bound.
