import os
import sys

repo = r"D:\CosyVoice"
os.chdir(repo)
sys.path[:0] = [repo, os.path.join(repo, "third_party", "Matcha-TTS")]
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from cosyvoice.cli.cosyvoice import CosyVoice3
from cosyvoice.cli import model as model_mod

model_dir = os.path.join(repo, "pretrained_models", "Fun-CosyVoice3-0.5B")
prompt_audio = r"C:\Users\EDY\Downloads\A_input_16k (2).wav"
text = "大家好，今天给大家分享一个超级实用的小技巧，看完记得点赞收藏，我们马上开始。"
prompt_text = "You are a helpful assistant.<|endofprompt|>" + open(
    r"D:\humen\outputs\ref_transcript.txt", encoding="utf-8"
).read().strip()

_orig_tts = model_mod.CosyVoice2Model.tts

def _debug_tts(self, *args, **kwargs):
    import threading
    import time as _time
    this_uuid = None
    # run original until thread starts - hack: call orig and catch? 
    # Instead wrap at token2wav
    return _orig_tts(self, *args, **kwargs)

_orig_token2wav = model_mod.CosyVoice2Model.token2wav

def _debug_token2wav(self, token, *args, **kwargs):
    print("token2wav token shape", tuple(token.shape), "finalize", kwargs.get("finalize"))
    return _orig_token2wav(self, token, *args, **kwargs)

model_mod.CosyVoice2Model.token2wav = _debug_token2wav

print("loading...")
model = CosyVoice3(model_dir, load_trt=False, fp16=False)
try:
    for i, res in enumerate(model.inference_zero_shot(text, prompt_text, prompt_audio, stream=False)):
        print("chunk", i, "shape", tuple(res["tts_speech"].shape))
except Exception as e:
    print("ERR", e)
print("END")
