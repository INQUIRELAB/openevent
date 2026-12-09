# big_buck_bunny_1s_320x180.mp4

Big Buck Bunny, (c) copyright 2008, Blender Foundation, www.bigbuckbunny.org. Licensed under the Creative Commons
Attribution 3.0 Unported licence (`CC-BY-3.0.txt` in this folder; https://creativecommons.org/licenses/by/3.0/). The
Peach project states the licence at https://peach.blender.org/about/.

Source: https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/360/Big_Buck_Bunny_360_10s_1MB.mp4, sha256
77145c94c11f3754207499158df22406e1fe7635553c1c86dc5e881dfeb32016 (640 x 360, H.264, 30 fps, 300 frames).

Changes: seconds 3 to 4 (frames 90 to 119), scaled to 320 x 180, audio removed, metadata removed, re-encoded with
ffmpeg 7.0.2 (johnvansickle.com static build):

```bash
ffmpeg -ss 3 -i Big_Buck_Bunny_360_10s_1MB.mp4 -frames:v 30 -vf scale=320:180:flags=area -an -c:v libx264 \
  -preset veryslow -crf 26 -pix_fmt yuv420p -g 30 -bf 0 -movflags +faststart -map_metadata -1 big_buck_bunny_1s_320x180.mp4
```

Result: 30175 bytes, sha256 ab128f31b7bae6c15cc162ccee77599493039d9f3e31323c3fb0e61a7deea314, H.264, 320 x 180,
30 frames declared and decoded, time base 1/15360.
