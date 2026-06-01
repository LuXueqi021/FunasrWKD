import os
import urllib.request
import soundfile
import torch
from funasr import AutoModel

wav_file = "/root/autodl-tmp/asr_example_zh.wav"
if not os.path.exists(wav_file):
    urllib.request.urlretrieve(
        "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav",
        wav_file,
    )

print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))

chunk_size = [0, 10, 5]
encoder_chunk_look_back = 4
decoder_chunk_look_back = 1

model = AutoModel(
    model="paraformer-zh-streaming",
    device="cuda:0",
    disable_update=True,
)

speech, sample_rate = soundfile.read(wav_file)
print("sample_rate:", sample_rate)

cache = {}
chunk_stride = chunk_size[1] * 960
total_chunk_num = int((len(speech) - 1) / chunk_stride + 1)

print("streaming result:")
for i in range(total_chunk_num):
    speech_chunk = speech[i * chunk_stride:(i + 1) * chunk_stride]
    is_final = i == total_chunk_num - 1
    res = model.generate(
        input=speech_chunk,
        cache=cache,
        is_final=is_final,
        chunk_size=chunk_size,
        encoder_chunk_look_back=encoder_chunk_look_back,
        decoder_chunk_look_back=decoder_chunk_look_back,
    )
    if res and res[0].get("text"):
        print(res[0]["text"], end="", flush=True)

print()
