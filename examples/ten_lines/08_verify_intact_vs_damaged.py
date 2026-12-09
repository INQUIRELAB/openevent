import tempfile
import event_vision_sdk as evs

fixtures = "crates/unievent-raw/fixtures/"
intact = fixtures + "fault_detect_evt3_control.raw"
damaged = fixtures + "fault_detect_evt3_duplicate_chunk.raw"
with tempfile.TemporaryDirectory() as tmp:
    seal = evs.cert.seal(intact, window_us=1000, out=tmp + "/intact.ueseal")
    for path in (intact, damaged):
        certificate = evs.cert.certify(path, seal=seal)
        print(path.split("/")[-1], certificate.file_identical, certificate)
