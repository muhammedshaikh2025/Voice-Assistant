import sounddevice as sd
import numpy as np
import queue
import json
import requests
from vosk import Model, KaldiRecognizer
import subprocess
import os

# ---------------- SETTINGS ----------------
VOSK_MODEL_PATH = "/home/pi/Gujarati-Voice-Assistant/Voice Assistants/vosk-model-small-en-us-0.15"
OLLAMA_MODEL = "qwen2.5:1.5b"  # Ollama model name

audio_q = queue.Queue()

# ---------------- AUDIO CALLBACK ----------------
def callback(indata, frames, time, status):
    audio_q.put(indata.copy())

# ---------------- VOICE INPUT ----------------
def voice_input():
    print("\n🎤 Speak now for 5 seconds...")

    duration = 5  # seconds
    fs = 16000    # sampling rate

    # Record audio
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
    sd.wait()  # wait until recording is done

    audio_bytes = audio.tobytes()

    # Speech-to-text
    recognizer = KaldiRecognizer(Model(VOSK_MODEL_PATH), fs)
    recognizer.AcceptWaveform(audio_bytes)
    result = json.loads(recognizer.Result())

    text = result.get("text", "").strip()
    print(f"🗣 You said: {text}")
    return text

# ---------------- OLLAMA QUERY ----------------
def ask_ollama(prompt):
    print("\n🤖 Processing...\n")

    url = "http://localhost:11434/api/generate"
    payload = {"model": OLLAMA_MODEL, "prompt": prompt}

    response = requests.post(url, json=payload, stream=True)
    collected = ""

    for line in response.iter_lines():
        if line:
            chunk = json.loads(line.decode()).get("response", "")
            print(chunk, end="", flush=True)
            collected += chunk

    print()  # new line
    return collected.strip()

# ---------------- VOICE OUTPUT (ESPEAK) ----------------
# ---------------- VOICE OUTPUT (ESPEAK FEMALE) ----------------
def speak(text):
    # -s 190 : speed, -ven+f3 : English female voice 3
    subprocess.call(['espeak', '-s', '190', '-ven+f3', text])


# ---------------- MAIN LOOP ----------------
def main():
    print("\n===== OFFLINE OLLAMA ASSISTANT =====")

    while True:
        print("\n1. Text Mode")
        print("2. Voice Mode")
        print("3. Exit")

        mode = input("\nChoose (1/2/3): ").strip()

        if mode == "3":
            print("\n👋 Exiting assistant...")
            break

        # ---------------- TEXT MODE ----------------
        if mode == "1":
            question = input("\n📝 Ask: ").strip()
            if question.lower() in ["exit", "quit", "bye"]:
                print("👋 Exiting assistant...")
                break

            answer = ask_ollama(question)
            print("\n🤖 Ollama:", answer)
            print("\n🔊 Speaking...")
            speak(answer)

        # ---------------- VOICE MODE ----------------
        elif mode == "2":
            question = voice_input()
            if question.strip() == "":
                print("❌ No voice detected. Try again.")
                continue

            answer = ask_ollama(question)
            print("\n🤖 Ollama:", answer)

            print("\n🔊 Speaking...")
            speak(answer)

        else:
            print("❌ Invalid choice! Try 1 / 2 / 3.")

if __name__ == "__main__":
    main()
