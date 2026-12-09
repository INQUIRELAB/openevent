import json
import statistics
import subprocess
import sys
import time

reps, cmd = int(sys.argv[1]), sys.argv[2:]
walls = []
for _ in range(reps):
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    walls.append(time.perf_counter() - t0)
print(json.dumps({"median_s": round(statistics.median(walls), 3), "walls_s": [round(w, 3) for w in walls], "cmd": cmd}))
