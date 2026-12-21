import argparse
import json
import time
import uuid
from datetime import datetime
from pathlib import Path

import adafruit_dht
import board
import numpy as np
import onnxruntime as ort
import redis
from moonshine_voice import MicTranscriber, ModelArch
from tokenizers import Tokenizer


REDIS_HOST = "finest-man-microfresh-83515.db.redis.io"
REDIS_PORT = 16501  
REDIS_USERNAME = "default"
REDIS_PASSWORD = "kUm8i3FMmWSKsvwboygAdJirh1hqXUZ1"

parser = argparse.ArgumentParser()
parser.add_argument("--threshold", type=float, default=0.5)
parser.add_argument("--model-dir", type=Path, default=Path("results"))
parser.add_argument("--interval", type=float, default=2.0)
args = parser.parse_args()

cloud_enabled = True
sampling_interval = max(1.0, min(5.0, args.interval))

MODEL_DIR = args.model_dir
GATEKEEPER_ONNX = args.model_dir / "gatekeeper_opt.onnx"
INTENT_ONNX = args.model_dir / "intent_classifier_opt.onnx"

TAU = args.threshold

tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
labels = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))

gk_session = ort.InferenceSession(str(GATEKEEPER_ONNX),providers=["CPUExecutionProvider"])
ic_session = ort.InferenceSession(str(INTENT_ONNX),providers=["CPUExecutionProvider"])

def softmax(logits):
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)

def classify_intent(text):
    text = text.strip()
    if not text:
        return "unknown", 0.0

    encoded = tokenizer.encode(text)
    inputs = {
        "input_ids": np.asarray([encoded.ids], dtype=np.int64),
        "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
    }

    gk_logits = gk_session.run(["logits"], inputs)[0][0]
    p_supp = float(softmax(gk_logits)[1])

    if p_supp < TAU:
        print("No escalation.")
        return "unknown", p_supp
    

    print("Escalation")
    ic_logits = ic_session.run(["logits"], inputs)[0][0]
    pred_id = int(np.argmax(ic_logits))
    return labels[pred_id], p_supp



def on_line(line):
    global cloud_enabled, sampling_interval

    transcript = (line.text if hasattr(line, "text") else str(line)).strip()
    if not transcript:
        return

    intent, p_supp = classify_intent(transcript)
    print(f"\nTranscript '{transcript}' -> intent={intent} (p_supp={p_supp:.3f})\n")

    if intent == "enable_cloud":
        cloud_enabled = True
        print("\nCLOUD ENABLED\n")

    elif intent == "disable_cloud":
        cloud_enabled = False
        print("\nCLOUD DISABLED\n")

    elif intent == "increase_interval":
        to_print = True
        if sampling_interval >= 5:
            to_print = False
            print("Max interval of 5 already reached")
        sampling_interval = min(5, sampling_interval + 1)
        if to_print:
            print(f"\nINTERVAL INCREASED TO {sampling_interval}\n")

    elif intent == "decrease_interval":
        to_print = True
        if sampling_interval <= 1:
            to_print = False
            print("Min interval of 1 already reached")
        sampling_interval = max(1, sampling_interval - 1)
        if to_print:
            print(f"\nINTERVAL DECREASED TO {sampling_interval}\n")

    else:
        print("Unknown command. No action executed.")



if __name__ == '__main__':
    mac_address = hex(uuid.getnode())

    dht_device = adafruit_dht.DHT11(board.D4)  
    redis_client = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        username=REDIS_USERNAME,
        password=REDIS_PASSWORD,
        decode_responses=True,
    )

    mic = (
        MicTranscriber()
        .language("en")
        .model_arch(ModelArch.TINY_STREAMING)
        .samplerate(44100)
        .blocksize(4096)
        .update_interval(1.0)
        .options({
            "decode_incomplete_lines": False,
            "return_audio_data": False,
        })
        .on_line(on_line)
    )

    mic.load()
    mic.start()
    print("Moonshine listener started")

    try:
        while True:
            try:
                temperature = dht_device.temperature
                humidity = dht_device.humidity
            except RuntimeError as err:
                print(f"DHT-11 reading failed: {err}")
                time.sleep(sampling_interval)
                continue

            if temperature is not None and humidity is not None:
                now = datetime.now()
                ts_str = now.strftime("%Y-%m-%d %H:%M:%S.%f")
                timestamp_ms = int(now.timestamp() * 1000)

                print(
                    f"{ts_str} - {mac_address}:temperature = {temperature} "
                    f"and humidity = {humidity}"
                )

                if cloud_enabled:
                    redis_client.ts().add(
                        f"{mac_address}:temperature", timestamp_ms, temperature
                    )
                    redis_client.ts().add(
                        f"{mac_address}:humidity", timestamp_ms, humidity
                    )
                else:
                    print("Cloud telemetry is off; skipping Redis upload.")

            time.sleep(sampling_interval)

    except KeyboardInterrupt:
        print("\nCycle stopped")
    finally:
        mic.stop()
        mic.close()
        dht_device.exit()
