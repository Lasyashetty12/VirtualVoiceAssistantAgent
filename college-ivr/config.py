import os

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "cjVigY5qzO86Huf0OWal")
ELEVENLABS_DEFAULT_MODEL_ID = os.getenv("ELEVENLABS_DEFAULT_MODEL_ID", "eleven_multilingual_v2")

# Language-specific voice map. Override any value via env vars for native-like voices.
ELEVENLABS_VOICE_MAP = {
    "en": os.getenv("ELEVENLABS_VOICE_ID_EN", ELEVENLABS_VOICE_ID),
    "hi": os.getenv("ELEVENLABS_VOICE_ID_HI", ELEVENLABS_VOICE_ID),
    "kn": os.getenv("ELEVENLABS_VOICE_ID_KN", ELEVENLABS_VOICE_ID),
    "ta": os.getenv("ELEVENLABS_VOICE_ID_TA", ELEVENLABS_VOICE_ID),
    "te": os.getenv("ELEVENLABS_VOICE_ID_TE", ELEVENLABS_VOICE_ID),
    "bn": os.getenv("ELEVENLABS_VOICE_ID_BN", ELEVENLABS_VOICE_ID),
    "ml": os.getenv("ELEVENLABS_VOICE_ID_ML", ELEVENLABS_VOICE_ID),
    "gu": os.getenv("ELEVENLABS_VOICE_ID_GU", ELEVENLABS_VOICE_ID),
    "pa": os.getenv("ELEVENLABS_VOICE_ID_PA", ELEVENLABS_VOICE_ID),
    "mr": os.getenv("ELEVENLABS_VOICE_ID_MR", ELEVENLABS_VOICE_ID),
    "or": os.getenv("ELEVENLABS_VOICE_ID_OR", ELEVENLABS_VOICE_ID),
    "as": os.getenv("ELEVENLABS_VOICE_ID_AS", ELEVENLABS_VOICE_ID),
    "ur": os.getenv("ELEVENLABS_VOICE_ID_UR", ELEVENLABS_VOICE_ID),
    "ne": os.getenv("ELEVENLABS_VOICE_ID_NE", ELEVENLABS_VOICE_ID),
}

LLM_MODEL = "google/flan-t5-base"
MAX_RESPONSE_TOKENS = 256
