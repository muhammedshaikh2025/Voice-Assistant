import json
import queue
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import pandas as pd
from rapidfuzz import fuzz, process
import subprocess
import sys
import os
from langdetect import detect

# ---------------- CONFIG ----------------
SAMPLE_RATE = 16000
TOP_K = 3
MIN_CONFIDENCE = 0.55

# Vosk models
MODEL_GU = "/home/pi/Gujarati-Voice-Assistant/guj/vosk-model-small-gu-0.42"
MODEL_EN = "/home/pi/Gujarati-Voice-Assistant/guj/vosk-model-small-en-us-0.15"

# CSV files
CSV_GU = "/home/pi/Gujarati-Voice-Assistant/guj/qa_gujarati.csv"
CSV_EN = "/home/pi/Gujarati-Voice-Assistant/guj/qa_english.csv"
# ----------------------------------------

# Check models
if not os.path.exists(MODEL_GU) or not os.path.exists(MODEL_EN):
    print("ERROR: Missing VOSK model. Please check paths.")
    sys.exit(1)

print("Loading Gujarati model...")
model_gu = Model(MODEL_GU)
rec_gu = KaldiRecognizer(model_gu, SAMPLE_RATE)

print("Loading English model...")
model_en = Model(MODEL_EN)
rec_en = KaldiRecognizer(model_en, SAMPLE_RATE)

# Load CSV data
df_gu = pd.read_csv(CSV_GU)
df_en = pd.read_csv(CSV_EN)

questions_gu = df_gu['question'].astype(str).tolist()
answers_gu = df_gu['answer'].astype(str).tolist()

questions_en = df_en['question'].astype(str).tolist()
answers_en = df_en['answer'].astype(str).tolist()

# Audio stream queue
q = queue.Queue()
def callback(indata, frames, time, status):
    if status:
        print("Audio status:", status)
    q.put(bytes(indata))


def tts(text, lang):
    """Use espeak-ng for TTS"""
    voice = "gu" if lang == "gu" else "en"
    try:
        subprocess.Popen(["espeak-ng", "-v", voice, "-s", "150", text])
    except:
        print("TTS error: espeak-ng not installed")


def fuzzy_match(query, questions, answers):
    result = process.extract(query, questions, scorer=fuzz.token_sort_ratio, limit=TOP_K)[0]
    match, score, idx = result
    return answers[idx], score / 100.0, match


def detect_language(text):
    try:
        lang = detect(text)
        if lang.startswith("gu"):
            return "gu"
        else:
            return "en"
    except:
        return "en"


print("\n🎤 Universal English + Gujarati Offline Assistant Started!")
print("Speak something... (Ctrl+C to stop)\n")

with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=8000, dtype='int16',
                       channels=1, callback=callback):

    try:
        while True:

            data = q.get()

            # Try both recognizers
            text = ""
            if rec_gu.AcceptWaveform(data):
                text = json.loads(rec_gu.Result()).get("text", "")

            if rec_en.AcceptWaveform(data):
                text = json.loads(rec_en.Result()).get("text", "")

            if not text:
                continue

            print("You said:", text)

            # detect language
            lang = detect_language(text)
            print("Detected Language:", lang)

            # choose correct CSV
            if lang == "gu":
                ans, score, matched_q = fuzzy_match(text, questions_gu, answers_gu)
            else:
                ans, score, matched_q = fuzzy_match(text, questions_en, answers_en)

            print(f"Matched (score={score:.2f}): {matched_q} -> {ans}")

            # low confidence fallback
            if score < MIN_CONFIDENCE:
                if lang == "gu":
                    fallback = "માફ કરજો, મને સમજાયું નહીં. ફરીથી કહો."
                else:
                    fallback = "Sorry, I did not understand. Please repeat."
                tts(fallback, lang)
            else:
                tts(ans, lang)

    except KeyboardInterrupt:
        print("\nStopped by user.")
