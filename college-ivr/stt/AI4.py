# ai4bharat_stt.py
# Standalone AI4Bharat STT module
# No token required, fully local

from stt import Inference  # From AI4Bharat repo
import torch

ACRONYM_FIX = {
    "IIM": "AIML",
    "CBSE": "CSE",
    "ECEE": "ECE"
}

def ai4bharat_stt(audio_path: str, lang: str = "hi"):
    """
    Transcribe Indian language audio using AI4Bharat local model
    audio_path: path to .wav file
    lang: one of 'hi','kn','ta','te','bn','ml','gu','pa'
    Returns: transcript string
    """
    try:
        # Load model (CPU by default, use 'cuda' if GPU)
        model = Inference(lang=lang, device="cpu")

        # Transcribe audio
        result = model.transcribe(audio_path)
        transcript = result.get("text", "").strip()

        # Apply acronym fixes
        words = transcript.split()
        words = [ACRONYM_FIX.get(w.upper(), w) for w in words]
        transcript = " ".join(words)

        return transcript

    except Exception as e:
        print("AI4Bharat STT ERROR:", e)
        return ""