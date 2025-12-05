# gujarati_assistant_female.py
import json
import queue
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import pandas as pd
from rapidfuzz import fuzz, process
import subprocess
import sys
import os

# ---------- CONFIG ----------
VOSK_MODEL_PATH = "/home/pi/Gujarati-Voice-Assistant/guj/vosk-model-small-gu-0.42"
SAMPLE_RATE = 16000
CSV_QA = "/home/pi/Gujarati-Voice-Assistant/guj/qa_gujarati.csv"  # Gujarati text CSV
MIN_CONFIDENCE = 0.5
TOP_K = 3
# ----------------------------

if not os.path.exists(VOSK_MODEL_PATH):
    print("ERROR: Vosk model not found at", VOSK_MODEL_PATH)
    sys.exit(1)

# Load Vosk model
model = Model(VOSK_MODEL_PATH)
rec = KaldiRecognizer(model, SAMPLE_RATE)
rec.SetWords(False)

# Load QA CSV
df = pd.read_csv(CSV_QA)
if 'question' not in df.columns or 'answer' not in df.columns:
    raise ValueError("CSV must have 'question' and 'answer' columns")

questions = df['question'].astype(str).tolist()
answers = df['answer'].astype(str).tolist()

# Audio queue
q = queue.Queue()
def callback(indata, frames, time, status):
    if status:
        print("Audio status:", status, file=sys.stderr)
    q.put(bytes(indata))

# ------------------------------
# eSpeak NG female TTS
# ------------------------------
def text_to_speech_espeak(text):
    """
    Uses Gujarati female voice 'gu+f3'.
    Speed (-s) and pitch (-p) can be adjusted.
    """
    try:
        subprocess.run([
            "espeak-ng",
            "-v", "gu+f3",   # Gujarati female
            "-s", "150",     # speed
            "-p", "40",      # pitch
            text
        ])
    except FileNotFoundError:
        print("❌ espeak-ng not found. Install: sudo apt install espeak-ng")

# ------------------------------
# Fuzzy match
# ------------------------------
def find_best_answer(transcript):
    results = process.extract(transcript, questions, scorer=fuzz.token_sort_ratio, limit=TOP_K)
    best_match, score, idx = results[0]
    return answers[idx], score/100.0, best_match

# ------------------------------
# Main loop
# ------------------------------
print("Starting Gujarati offline assistant (female voice). Speak now... (Ctrl+C to stop)")

with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=8000, dtype='int16',
                       channels=1, callback=callback):
    try:
        while True:
            data = q.get()
            if rec.AcceptWaveform(data):
                res = rec.Result()
                j = json.loads(res)
                text = j.get("text", "").strip()
                if text:
                    print("You said:", text)
                    ans, score, matched_q = find_best_answer(text)
                    print(f"Matched (score={score:.2f}): '{matched_q}' -> Answer: {ans}")
                    
                    # Low confidence fallback
                    if score < MIN_CONFIDENCE:
                        fallback = "માફ કરજો, મને સારું સમજાતું નથી. ફરી કહીશ?"
                        print("Low confidence, responding fallback.")
                        text_to_speech_espeak(fallback)
                    else:
                        text_to_speech_espeak(ans)
            else:
                # optional partial results
                pass
    except KeyboardInterrupt:
        print("\nStopped by user")
