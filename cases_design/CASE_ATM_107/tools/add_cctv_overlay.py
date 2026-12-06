"""Burn a ticking CCTV clock and a camera label into a clip.

Usage:
  python add_cctv_overlay.py IN.mp4 OUT.mp4 --start "2026-11-20 08:59:00" --label CAM_BLDG_07

--start is the time the camera's OWN clock shows on the first frame (for the slow door
camera this is the shown time, not the real time). Needs ffmpeg on PATH.
"""
import argparse, calendar, shutil, subprocess, sys, time
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--start", required=True, help='e.g. "2026-11-20 08:59:00"')
    ap.add_argument("--label", required=True, help="e.g. CAM_BLDG_07")
    ap.add_argument("--fontsize", type=int, default=0, help="default: 1/22 of the frame height")
    a = ap.parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH")
    epoch = calendar.timegm(time.strptime(a.start, "%Y-%m-%d %H:%M:%S"))
    fs = str(a.fontsize) if a.fontsize else "h/22"
    clock = ("drawtext=text='%{pts\\:gmtime\\:" + str(epoch) + "\\:%Y-%m-%d %H\\\\\\:%M\\\\\\:%S}'"
             f":x=w*0.02:y=h*0.03:fontsize={fs}:fontcolor=white:borderw=2:bordercolor=black")
    label = (f"drawtext=text='{a.label}':x=w*0.02:y=h*0.03+{fs}*1.3:fontsize={fs}"
             ":fontcolor=white:borderw=2:bordercolor=black")
    tmp = Path(a.out).with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-y", "-i", a.inp, "-vf", f"{clock},{label}", "-c:v", "libx264", "-crf", "20",
           "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", str(tmp)]
    subprocess.run(cmd, check=True)
    tmp.replace(a.out)
    print("wrote", a.out)

if __name__ == "__main__":
    main()
