import glob

import event_vision_sdk


def attached_on_linux():
    for d in glob.glob("/sys/bus/usb/devices/*"):
        try:
            with open(f"{d}/idVendor") as v, open(f"{d}/idProduct") as p:
                if (v.read().strip(), p.read().strip()) == ("1409", "8e00"):
                    return True
        except OSError:
            pass
    return False


def test_usb_preflight_without_a_camera_names_the_missing_camera_and_never_prompts():
    attached = attached_on_linux()
    try:
        event_vision_sdk.usb_preflight()
    except FileNotFoundError as e:
        assert not attached, f"an attached camera must not read as absent: {e}"
        assert "1409:8e00" in str(e) and "plug the camera" in str(e), e
        return
    except OSError as e:
        if attached:
            assert "present" in str(e) or "set up" in str(e), e
            return
        raise AssertionError(f"an absent camera must read as absent, not {type(e).__name__}: {e}")
    assert attached, "no IMX636 is attached to the test host, yet the preflight said ready"
