# Step 3. Make the clips look like CCTV, then burn in the clock

Needs ffmpeg. Run from the folder holding the raw downloads from Flow.

## 3a. Degrade (CCTV look) and cut to exactly 8 s

```
ffmpeg -y -i raw_door_0859.mp4 -t 8 -vf "scale=1280:720,eq=saturation=0.8:contrast=1.05,noise=alls=6:allf=t,unsharp=3:3:-0.3" -r 15 -c:v libx264 -crf 28 -an door_0859_cctv.mp4
ffmpeg -y -i raw_door_0917.mp4 -t 8 -vf "scale=1280:720,eq=saturation=0.8:contrast=1.05,noise=alls=6:allf=t,unsharp=3:3:-0.3" -r 15 -c:v libx264 -crf 28 -an door_0917_cctv.mp4
ffmpeg -y -i raw_shop_0919.mp4 -t 8 -vf "scale=640:360,eq=saturation=0.75,noise=alls=10:allf=t,scale=1280:720" -r 12 -c:v libx264 -crf 32 -an shop_0919_cctv.mp4
```

The shop camera is made rougher on purpose (low resolution): it is 30 m away and cheap.

## 3b. Burn in each camera's own clock and label

`--start` is what the camera's own clock showed on the first frame. For the door camera this is the
**slow** time (real time minus 120 s); do not correct it.

```
python tools/add_cctv_overlay.py door_0859_cctv.mp4 door_0859.mp4 --start "2026-11-20 08:59:00" --label CAM_BLDG_07
python tools/add_cctv_overlay.py door_0917_cctv.mp4 door_0917.mp4 --start "2026-11-20 09:17:08" --label CAM_BLDG_07
python tools/add_cctv_overlay.py shop_0919_cctv.mp4 shop_0919.mp4 --start "2026-11-20 09:19:55" --label SHOP_CAM_SSM_1
```

Copy door_0859.mp4, door_0917.mp4 and shop_0919.mp4 into `CASE_ATM_107/video/`.

## 3c. Check

Open each clip and pause at the key second: door_0859 at 5 s should show 08:59:05, door_0917 at 4 s
should show 09:17:12, shop_0919 at 7 s should show 09:20:02. No face anywhere.
