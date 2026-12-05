"""Make audio/interview_01.wav (the guard's police interview) with free Indian-English voices.

  pip install edge-tts          (free; needs internet)      + ffmpeg on PATH
  python make_interview_audio.py interview_01.wav
  python make_interview_audio.py interview_01.wav --test-tones   (offline check: beeps instead of speech)

Each line starts at its offset from the script, or just after the previous line if speech runs long.
Output: 16 kHz mono WAV, 4:20 long, with faint room tone, ready for Whisper + pyannote.
"""
import argparse, asyncio, shutil, subprocess, sys, tempfile
from pathlib import Path

SI = ("en-IN-NeerjaNeural", "+0%")      # Sub-Inspector Kavitha Hegde
GUARD = ("en-IN-PrabhatNeural", "-8%")  # Ramesh Gowda, a little slower

LINES = [
 (0,   SI,    "Statement of Ramesh Gowda, security guard, Deccan Cooperative Bank A T M, 100 Feet Road. Today is 23rd November. Tell me about Friday, the 20th."),
 (12,  GUARD, "Madam, I came at seven. Thursday evening bank people phoned me, CashLink technician will come at nine to repair the machine."),
 (24,  SI,    "And did the technician come?"),
 (26,  GUARD, "Yes, madam. He came around nine-thirty ."),
 (31,  SI,    "How did you know he was from CashLink?"),
 (34,  GUARD, "Grey CashLink jacket, the orange badge, CashLink cap. Red tool box. He said, CashLink, nine o'clock ticket. Bank told me nine, so I let him go."),
 (46,  SI,    "Did you see his face?"),
 (48,  GUARD, "Not properly, madam. Cap was low, he was looking down. I am new at that A T M, three weeks only. I don't know the CashLink people."),
 (59,  SI,    "Do you know a technician called Suresh Naidu?"),
 (62,  GUARD, "No, madam. Never met. Name I am hearing first time."),
 (68,  SI,    "How did he come? Vehicle?"),
 (70,  GUARD, "He walked from across the road. After, I saw he went back to a black bike there, near the medical shop."),
 (79,  SI,    "How long was he inside?"),
 (81,  GUARD, "Fifteen, twenty minutes."),
 (85,  SI,    "Could you see what he was doing?"),
 (87,  GUARD, "No, madam. Glass is dark."),
 (91,  SI,    "When did he come out?"),
 (93,  GUARD, "Around nine-forty-five. He had the tool box, and one black bag on his back. Bag was full. Going in, I did not see any bag."),
 (108, SI,    "Did that seem strange?"),
 (110, GUARD, "I thought spare parts, old parts. They carry things."),
 (117, SI,    "Then?"),
 (118, GUARD, "He said, Done, sir, crossed the road, took the bike and went towards Domlur side."),
 (126, SI,    "What did you tell the manager on Saturday?"),
 (129, GUARD, "I told sir, CashLink came at nine like bank said, he was inside some time and went."),
 (137, SI,    "Anybody else go in?"),
 (139, GUARD, "Only customers. Nobody else from any company."),
 (145, SI,    "Okay. That's all for now."),
]
TOTAL = 260  # 4 min 20 s; the tail is paperwork and silence

def dur(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())

async def synth(text, voice, rate, out):
    import edge_tts
    await edge_tts.Communicate(text, voice, rate=rate).save(str(out))

def tone(i, text, out):
    secs = max(1.0, len(text) / 15)
    freq = 440 if i % 2 == 0 else 660
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={secs}", str(out)], check=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--test-tones", action="store_true")
    a = ap.parse_args()
    if not shutil.which("ffmpeg"): sys.exit("ffmpeg not found on PATH")
    work = Path(tempfile.mkdtemp())
    clips, t_prev_end = [], 0.0
    for i, (off, (voice, rate), text) in enumerate(LINES):
        f = work / f"l{i:02d}.mp3"
        if a.test_tones: tone(i, text, f)
        else: asyncio.run(synth(text, voice, rate, f))
        start = max(float(off), t_prev_end + 0.4)
        clips.append((f, start)); t_prev_end = start + dur(f)
        if start > off + 0.5: print(f"line {i}: starts at {start:.1f}s (script said {off}s)")
    inputs = []
    for f, _ in clips: inputs += ["-i", str(f)]
    inputs += ["-f", "lavfi", "-i", f"anoisesrc=color=brown:amplitude=0.012:duration={TOTAL}:sample_rate=16000"]
    parts = [f"[{k}:a]aresample=16000,aformat=channel_layouts=mono,adelay={int(s*1000)}:all=1[a{k}]" for k, (_, s) in enumerate(clips)]
    n = len(clips)
    mix = "".join(f"[a{k}]" for k in range(n)) + f"[{n}:a]amix=inputs={n+1}:normalize=0,atrim=0:{TOTAL}[out]"
    cmd = ["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex", ";".join(parts + [mix]),
           "-map", "[out]", "-ar", "16000", "-ac", "1", a.out]
    subprocess.run(cmd, check=True)
    print(f"wrote {a.out} ({dur(a.out):.1f} s)")

if __name__ == "__main__":
    main()
