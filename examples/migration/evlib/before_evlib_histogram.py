import sys
import evlib

events = evlib.load_events(sys.argv[1])
hist = evlib.create_stacked_histogram(events, height=480, width=640, bins=10, window_duration_ms=50.0)
hist.write_parquet(sys.argv[2])
