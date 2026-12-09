import sys
import event_vision_sdk as evs
for path in sys.argv[1:]:
    ledger = evs.read(path).ledger
    print(f"{path}\n  clean={ledger.is_clean} clean_except_declared={ledger.clean_except_declared} events_lost={ledger.events_lost}")
    for row in ledger.summary():
        print("  ", row)
    print("  ", evs.diagnose(path).receipt["explain"])
