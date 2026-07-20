import gc
import os
import sys
import faulthandler

faulthandler.enable()
repo = r"D:\CosyVoice"
os.chdir(repo)
sys.path[:0] = [repo, os.path.join(repo, "third_party", "Matcha-TTS")]
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

print("torch", torch.__version__, "cuda", torch.cuda.is_available())
model_dir = os.path.join(repo, "pretrained_models", "Fun-CosyVoice3-0.5B")

print("step1: import CosyVoice3")
from cosyvoice.cli.cosyvoice import CosyVoice3

print("step2: construct")
m = CosyVoice3(model_dir, load_trt=False, fp16=False)
print("step3: ok, sample_rate", m.sample_rate)
del m
gc.collect()
print("DIAG_OK")
