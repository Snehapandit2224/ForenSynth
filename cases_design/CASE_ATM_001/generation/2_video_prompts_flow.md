# Step 2. The three video clips (Google Flow, Veo)

Three 8-second clips. They go into CASE_ATM_107/video/.

| File | Camera | Shown start (burned in later) | Key moment |
| --- | --- | --- | --- |
| video/door_0859.mp4 | CAM_BLDG_07 | 2026-11-20 08:59:00 | visitor goes in at 5 s (shows 08:59:05) |
| video/door_0917.mp4 | CAM_BLDG_07 | 2026-11-20 09:17:08 | visitor comes out at 4 s (shows 09:17:12) |
| video/shop_0919.mp4 | SHOP_CAM_SSM_1 | 2026-11-20 09:19:55 | gets on the bike at 3 s, rides off at 7 s |

The door camera's clock is 120 s slow on purpose. Do not "fix" the times: the overlay shows the
camera's own wrong clock (step 3).

**Settings for every clip (Flow):** model Veo 3.1 Fast (or Lite if you are short of credits),
mode **Ingredients to Video** (or **Frames to Video** with a first frame you composed from the
plate and the characters), aspect 16:9, 8 s, 1 output, **no audio** (CCTV has none).
Generate clean video: do not ask for "grainy" or "degraded" (Veo then warps the picture).
The CCTV look is added afterwards with ffmpeg (step 3).

If a face becomes visible, the cap brim slips, or the man looks into the camera, regenerate.

## V1. video/door_0859.mp4: the visitor goes in

Ingredients: R3 (plate), R1 (visitor), R2 (guard).

```
Static high-angle CCTV shot from a camera fixed about 3 metres above the glass door of a small ATM
booth, looking steeply down (use the plate image exactly; the camera never moves). The guard from
the reference sits on the blue plastic chair right of the door, looking at his phone.
0-2 s: the man from the character sheet walks up the footpath from the bottom of the frame towards
the door, red toolbox in his right hand, navy cap pulled low, head down. No bag on his back.
2-4 s: he stops beside the guard for a moment; the guard glances up and waves him towards the door.
4-5 s: he pulls the dark glass door open and steps inside at the 5-second mark.
5-8 s: the door swings shut; the guard looks back down at his phone.
Only the top of the cap and the shoulders are ever visible, never the face. Realistic walking speed,
natural light, no camera movement, no text on screen.
```

## V2. video/door_0917.mp4: the visitor comes out

Ingredients: R3, R1 (back view with the full backpack), R2.

```
Same static high-angle CCTV shot from above the ATM booth door (use the plate exactly; no camera
movement). The guard sits on the blue chair right of the door.
0-3 s: the dark glass door stays closed; the guard scrolls his phone.
3-4 s: the door opens and the man from the character sheet steps out at the 4-second mark. He now
wears a black nylon backpack, visibly full, on both shoulders, and carries the red toolbox in his
right hand. Navy cap low, head down.
4-5 s: he gives the guard a small nod without stopping.
5-8 s: he walks away from the camera down the footpath towards the road and out of the bottom of the
frame; we see only his back and the backpack.
Never show the face. Natural light, no text on screen.
```

## V3. video/shop_0919.mp4: the ride-off

Ingredients: R4 (plate), R1.

```
Static wide CCTV shot from high above a pharmacy entrance, looking across a city road (use the plate
exactly; no camera movement). The black motorcycle is parked at the left of the frame.
0-3 s: the man from the character sheet, black backpack full on both shoulders, red toolbox in hand,
walks from the road towards the motorcycle with his head bowed and the navy cap hiding his face.
3 s: he swings onto the motorcycle, the toolbox resting on the tank, his back to the camera.
3-7 s: he starts the motorcycle and pulls out.
7-8 s: he rides off to the left along the road and leaves the frame.
He is small in the frame; only his side and back are seen, never the face. The number plate is not
readable. A couple of distant vehicles pass. No text on screen.
```
