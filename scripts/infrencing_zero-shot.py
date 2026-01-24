
import json, os
from pathlib import Path

from orpheus.core.engine import OrpheusEngine

repo = Path('/root/TTS_thing/Orpheus_somya_TTS')
train_json = repo / 'data' / 'clone_train.json'
items = json.loads(train_json.read_text(encoding='utf-8'))
ex = items[0]
ref_audio = "GNR_hi.wav"
text = "इस खंड में द्यूत में हारने के पश्चात् पांडवों के वनवास की कथा है। कुंती, पाण्डु के साथ शत-श्रृंग पर वनवास करने गई थी।"

out_dir = repo / 'output'
out_dir.mkdir(parents=True, exist_ok=True)
out_wav = out_dir / 'clone.wav'

engine = OrpheusEngine(
    model_path='somyalab/Somya-IndicTTS',
    adapter_path=str(repo / 'models' / 'clone_adapter' / 'final_model'),
    mode='clone'
)

ok = engine.clone(
    ref_audio_path=ref_audio,
    text=text,
    output_path=str(out_wav),
    ref_duration=6.0,
)
print('clone_ok:', ok)
print('out_wav:', out_wav)
