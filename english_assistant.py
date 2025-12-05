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
VOSK_MODEL_PATH = "/home/pi/Gujarati-Voice-Assistant/guj/vosk-model-small-en-us-0.15"  # English Vosk model
SAMPLE_RATE = 16000
CSV_QA = "/home/pi/Gujarati-Voice-Assistant/guj/qa_english.csv"          # CSV with columns: question, answer
MIN_CONFIDENCE = 0.5
TOP_K = 3
# ----------------------------

# Check model exists
if not os.path.exists(VOSK_MODEL_PATH):
    print("ERROR: Vosk model not found at", VOSK_MODEL_PATH)
    print("Download English model from VOSK:  https://alphacephei.com/vosk/models")
    sys.exit(1)

# Load Vosk model
model = Model(VOSK_MODEL_PATH)
rec = KaldiRecognizer(model, SAMPLE_RATE)
rec.SetWords(False)

# Load QA pairs
df = pd.read_csv(CSV_QA)
if 'question' not in df.columns or 'answer' not in df.columns:
    raise ValueError("CSV must contain 'question' and 'answer' columns")

questions = df['question'].astype(str).tolist()
answers = df['answer'].astype(str).tolist()

# Audio streaming
q = queue.Queue()
def callback(indata, frames, time, status):
    if status:
        print("Audio status:", status, file=sys.stderr)
    q.put(bytes(indata))

# English TTS (female voice)
def text_to_speech_espeak(text):
    # en+f3 = female English voice
    cmd = ['espeak-ng', '-v', 'en+f3', '-s', '150', '-p', '50', text]
    try:
        subprocess.Popen(cmd)
    except FileNotFoundError:
        print("ERROR: espeak-ng not installed / not in PATH.")
        print("Install:  sudo apt install espeak-ng")

# Answer retrieval using fuzzy match
def find_best_answer(transcript):
    results = process.extract(transcript, questions,
                              scorer=fuzz.token_sort_ratio,
                              limit=TOP_K)
    best_match, score, idx = results[0]
    return answers[idx], score/100.0, best_match

print("Starting English offline assistant (female voice). Speak now... (Ctrl+C to stop)")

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

                    if score < MIN_CONFIDENCE:
                        fallback = "Sorry, I did not understand. Can you repeat?"
                        print("Low confidence, using fallback.")
                        text_to_speech_espeak(fallback)
                    else:
                        text_to_speech_espeak(ans)

    except KeyboardInterrupt:
        print("\nStopped by user")
