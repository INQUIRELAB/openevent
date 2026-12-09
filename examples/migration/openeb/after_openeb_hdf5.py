import sys
import event_vision_sdk as evs

evs.write(sys.argv[2], evs.read(sys.argv[1]), format="hdf5")
