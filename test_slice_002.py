import os
import time
import urllib.request
import soundfile
import torch
from funasr import AutoModel

def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

wav_file = "/root/autodl-tmp/slice_002_16k.wav"
if not os.path.exists(wav_file):
    urllib.request.urlretrieve(
        "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav",
        wav_file,
    )

print("cuda available:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO CUDA")

chunk_size = [0, 10, 5]
encoder_chunk_look_back = 4
decoder_chunk_look_back = 1

model = AutoModel(
    model="paraformer-zh-streaming",
    device="cuda:0",
    disable_update=True,
    disable_pbar=True,
)

speech, sample_rate = soundfile.read(wav_file)
print("sample_rate:", sample_rate)

cache = {}
chunk_stride = chunk_size[1] * 960
total_chunk_num = int((len(speech) - 1) / chunk_stride + 1)

texts = []
for i in range(total_chunk_num):
    speech_chunk = speech[i * chunk_stride:(i + 1) * chunk_stride]
    is_final = i == total_chunk_num - 1

    sync_cuda()
    start_time = time.perf_counter()
    res = model.generate(
        input=speech_chunk,
        cache=cache,
        is_final=is_final,
        chunk_size=chunk_size,
        encoder_chunk_look_back=encoder_chunk_look_back,
        decoder_chunk_look_back=decoder_chunk_look_back,
    )
    sync_cuda()

    infer_time_ms = (time.perf_counter() - start_time) * 1000
    audio_ms = len(speech_chunk) / sample_rate * 1000
    rtf = infer_time_ms / audio_ms if audio_ms > 0 else 0

    print(
        f"chunk {i+1}/{total_chunk_num} "
        f"infer_time_ms={infer_time_ms:.2f} "
        f"audio_ms={audio_ms:.0f} "
        f"rtf={rtf:.3f}: {res}"
    )

    if res and res[0].get("text"):
        texts.append(res[0]["text"])

print("FINAL_TEXT:", "".join(texts))
