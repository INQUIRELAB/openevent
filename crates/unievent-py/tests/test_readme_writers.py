import json
import pathlib
import re
import subprocess
import sys

README = pathlib.Path(__file__).parent.parent / "README.md"
BUILT_IN = "import json, event_vision_sdk as ue; print(json.dumps([[f['name'], *f['aliases']] for f in ue.formats() if f['role'] == 'write']))"


def test_the_wheel_readme_names_every_registered_writer():
    text = README.read_text()
    para = re.search(r"- \*\*Writers\.\*\*(.*?)(?=\n- \*\*)", text, re.S)
    assert para, "the README has a Writers bullet"
    words = set(re.findall(r"[a-z0-9]+", para.group(1).lower()))
    writers = json.loads(subprocess.run([sys.executable, "-c", BUILT_IN], capture_output=True, text=True, check=True, timeout=120).stdout)
    missing = [names[0] for names in writers if not set(names) & words]
    assert writers and "evs.write(" in para.group(1) and not missing, f"README_MUST_NAME_EVERY_WRITER: missing {missing}"
