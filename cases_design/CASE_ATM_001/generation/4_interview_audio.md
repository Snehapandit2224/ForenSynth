# Step 4. The guard's recorded interview (audio/interview_01.wav)

One file. Two speakers: Sub-Inspector Kavitha Hegde (female) and the
guard Ramesh Gowda (male). 4 min 20 s; speech fills the first 2.5 minutes, then paperwork and silence.

## Make it (free)

```
pip install edge-tts
python tools/make_interview_audio.py interview_01.wav
```

It uses Microsoft's free neural voices en-IN-NeerjaNeural (Sub-Inspector) and en-IN-PrabhatNeural
(guard, a little slower), places each line at its time, adds faint room tone and writes a 16 kHz mono
WAV. Copy interview_01.wav into `CASE_ATM_107/audio/`.

`python tools/make_interview_audio.py test.wav --test-tones` checks the mixing offline (beeps instead
of speech).

Alternative: record it with two real people reading the script below on a phone, in a quiet room,
then convert with `ffmpeg -i rec.m4a -ar 16000 -ac 1 interview_01.wav`.

## The script

The guard's times ("nine-thirty", "nine-forty-five") are wrong on purpose: the real times are 09:01
and 09:19. Keep them as written.

| Time | Speaker | Words |
| --- | --- | --- |
| 00:00 | Kavitha Hegde | Statement of Ramesh Gowda, security guard, Deccan Cooperative Bank ATM, 100 Feet Road. Today is 23rd November. Tell me about Friday, the 20th. |
| 00:12 | Ramesh Gowda | Madam, I came at seven. Thursday evening bank people phoned me, CashLink technician will come at nine to repair the machine. |
| 00:24 | Kavitha Hegde | And did the technician come? |
| 00:26 | Ramesh Gowda | Yes, madam. Around nine-thirty he came. |
| 00:31 | Kavitha Hegde | How did you know he was from CashLink? |
| 00:34 | Ramesh Gowda | Grey CashLink jacket, the orange badge, CashLink cap. Red tool box. He said "CashLink, nine o'clock ticket". Bank told me nine, so I let him go. |
| 00:46 | Kavitha Hegde | Did you see his face? |
| 00:48 | Ramesh Gowda | Not properly, madam. Cap was low, he was looking down. I am new at that ATM, three weeks only. I don't know the CashLink people. |
| 00:59 | Kavitha Hegde | Do you know a technician called Suresh Naidu? |
| 01:02 | Ramesh Gowda | No, madam. Never met. Name I am hearing first time. |
| 01:08 | Kavitha Hegde | How did he come? Vehicle? |
| 01:10 | Ramesh Gowda | He walked from across the road. After, I saw he went back to a black bike there, near the medical shop. |
| 01:19 | Kavitha Hegde | How long was he inside? |
| 01:21 | Ramesh Gowda | Fifteen, twenty minutes. |
| 01:25 | Kavitha Hegde | Could you see what he was doing? |
| 01:27 | Ramesh Gowda | No, madam. Glass is dark. |
| 01:31 | Kavitha Hegde | When did he come out? |
| 01:33 | Ramesh Gowda | Around nine-forty-five. He had the tool box, and one black bag on his back. Bag was full. Going in, I did not see any bag. |
| 01:48 | Kavitha Hegde | Did that seem strange? |
| 01:50 | Ramesh Gowda | I thought spare parts, old parts. They carry things. |
| 01:57 | Kavitha Hegde | Then? |
| 01:58 | Ramesh Gowda | He said "Done, sir", crossed the road, took the bike and went towards Domlur side. |
| 02:06 | Kavitha Hegde | What did you tell the manager on Saturday? |
| 02:09 | Ramesh Gowda | I told sir, CashLink came at nine like bank said, he was inside some time and went. |
| 02:17 | Kavitha Hegde | Anybody else go in? |
| 02:19 | Ramesh Gowda | Only customers. Nobody else from any company. |
| 02:25 | Kavitha Hegde | Okay. That's all for now. |
| 02:27 to 04:20 | (nobody) | Paperwork, a door, silence. |
