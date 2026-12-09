"""Write two buffers.csv files for `event_vision_sdk latency audit-buffers`: one clean, one where frame starts jump a
whole frame period ahead at buffer 20 while the sequence numbers keep counting by one.

usage: python audit_buffers_csv.py <folder>
"""
import os
import sys

folder = sys.argv[1]
for name, jump in (("clean.csv", 0), ("hidden.csv", 4_000_000)):
    rows = ["k,frame_start_ns,dq_ns,seq"]
    for i in range(40):
        start = 1_000_000_000 + i * 4_000_000 + (jump if i >= 20 else 0)  # 4 ms frames
        rows.append(f"{i // 10},{start},{start + 500_000},{i}")
    with open(os.path.join(folder, name), "w") as f:
        f.write("\n".join(rows) + "\n")
    print("wrote", os.path.join(folder, name))
