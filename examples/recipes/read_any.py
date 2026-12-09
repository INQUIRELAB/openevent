import sys
import event_vision_sdk as evs
for path in sys.argv[1:]:
    rec = evs.open(path)
    ev = rec.read()
    print(f"{rec.format:6} {rec.geometry[0]}x{rec.geometry[1]:<5} {len(ev):>11,} events  t {ev.t0}..{ev.t1}  clean_except_declared={ev.ledger.clean_except_declared}  {path}")
