from asterisk.agi import AGI
from stt.whisper_stt import transcribe_audio
from utils.audio_utils import preprocess_audio
from llm.llm_engine import generate_response
from tts.elevenlabs_tts import text_to_speech
import os

agi = AGI()
agi.verbose("Starting AI Voice Agent FastAGI")

try:
    # Record caller voice
    audio_file = "/tmp/caller.wav"
    agi.record_file("/tmp/caller", "wav", max_len=10)
    
    # Preprocess
    clean_file = preprocess_audio(audio_file, "/tmp/caller_clean.wav")
    
    # Transcribe (force Hindi for Indian queries)
    text, lang = transcribe_audio(clean_file, lang="hi")
    agi.verbose(f"User: {text} ({lang})")
    
    # Query ERP / LLM
    agent_response = generate_response(text)
    
    # Generate TTS
    tts_file = text_to_speech(agent_response, "/tmp/agent.wav")
    
    # Play response
    agi.stream_file("/tmp/agent")
    
except Exception as e:
    agi.verbose(f"Error: {e}")
