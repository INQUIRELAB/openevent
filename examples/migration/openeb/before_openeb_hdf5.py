import sys
from metavision_sdk_stream import Camera, CameraStreamSlicer, HDF5EventFileWriter

camera = Camera.from_file(sys.argv[1])
writer = HDF5EventFileWriter(sys.argv[2])
writer.add_metadata_map_from_camera(camera)
for evs_slice in CameraStreamSlicer(camera.move()):
    writer.add_cd_events(evs_slice.events)
writer.close()
