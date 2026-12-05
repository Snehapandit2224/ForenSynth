import asyncio, tempfile, subprocess, wave, sys
from pathlib import Path
import edge_tts

DIALOGUE = [
('F', 'Statement of Ramesh Gowda, security guard, Deccan Cooperative Bank ATM, 100 Feet Road. Today is 23rd November. Tell me about Friday, the 20th.'),
('M', 'Madam, I came at seven. On thursday evening bank people phoned me and told me that the Cash Link technician will come tomorrow (that is Friday) at nine to repair the machine.'),
('F', 'And did the technician come on Friday?'),
('M', 'Yes, madam. Around nine-thirty he came.'),
('F', 'How did you know he was from Cash Link?'),
('M', 'He was wearing a Grey Cash Link jacket, the orange badge,and a Cash Link cap. He also had a Red tool box. He said "Cash Link, nine o\'clock ticket". The bank had informed me that he will come at 9, so I let him go.'),
('F', 'Did you see his face?'),
('M', "Not properly, madam. His Cap was low, and he was looking down. I am new at the ATM, and have been here for three weeks only. I don't know the Cash Link people."),
('F', 'Do you know a technician called Suresh Naidu?'),
('M', 'No, madam. Never met. I am hearing his name for the first time.'),
('F', 'How did he come? any Vehicle?'),
('M', 'He walked from across the road. Later, I saw that he went back to a black bike there, near the medical shop.'),
('F', 'How long was he inside?'),
('M', 'Fifteen, twenty minutes.'),
('F', 'Could you see what he was doing?'),
('M', 'No, madam. The atm Glass is dark.'),
('F', 'When did he come out?'),
('M', 'Around nine-forty-five. He had the tool box, and one black bag on his back. The Bag was full , but when he was going inside, I did not see any bag.'),
('F', 'Did that seem strange?'),
('M', 'Not really ,I thought the bag had spare parts or things technicians carry.'),
('F', 'Then?'),
('M', 'He said "Done, sir", crossed the road, took the bike and went towards Richmond Town.'),
('F', 'What did you tell the manager on Saturday?'),
('M', 'I told sir that Cash Link technician had come at nine like the bank had said, he was inside for some time and went.'),
('F', 'Anybody else went in?'),
('M', 'Only customers. Nobody else from any company.'),
('F', "Okay. That's all for now."),
]
# Original guard TTS rate is unknown; +0% is a natural starting point.
RATES = {'F': '+0%', 'M': '+0%'}
VOICES = {'F': 'en-IN-NeerjaNeural', 'M': 'en-IN-PrabhatNeural'}
async def main():
    output = Path(sys.argv[1] if len(sys.argv)>1 else 'interview_01_revised.wav')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        chunks = []
        for i,(speaker, words) in enumerate(DIALOGUE):
            mp3 = Path(tmp)/f'{i}.mp3'
            await edge_tts.Communicate(words, VOICES[speaker], rate=RATES[speaker]).save(str(mp3))
            pcm = subprocess.check_output(['ffmpeg','-v','error','-i',str(mp3),'-af','silenceremove=start_periods=1:start_duration=0.03:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_duration=0.03:start_threshold=-45dB,areverse','-ar','16000','-ac','1','-f','s16le','-'])
            if not pcm: raise RuntimeError(f'Empty dialogue {i+1}')
            chunks.append(pcm)
            gap = 0.65 if i<len(DIALOGUE)-1 else 0.5
            chunks.append(bytes(round(16000*gap)*2))
            print(f'{i+1}/{len(DIALOGUE)} generated')
        with wave.open(str(output),'wb') as out:
            out.setparams((1,2,16000,0,'NONE','not compressed'))
            out.writeframes(b''.join(chunks))
    print(f'Synthetic interview saved: {output}')
if __name__ == '__main__': asyncio.run(main())
