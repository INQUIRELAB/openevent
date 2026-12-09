import tempfile
import event_vision_sdk as evs

path = "crates/unievent-raw/fixtures/fault_detect_evt3_control.raw"
with tempfile.TemporaryDirectory() as tmp:
    seal = evs.cert.seal(path, window_us=1000, out=tmp + "/control.ueseal")
    certificate = evs.cert.certify(path, seal=seal)
print(certificate)
print(certificate.file_identical, len(certificate), len(certificate.kept()))
