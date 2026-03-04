import os

from elevenlabs import save
from elevenlabs.client import ElevenLabs

from config import ELEVENLABS_API_KEY, ELEVENLABS_VOICE_ID

client = ElevenLabs(api_key=ELEVENLABS_API_KEY)


def text_to_speech(text, lang="en", output_path="audio/output/agent.wav"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    audio = client.text_to_speech.convert(
        voice_id=ELEVENLABS_VOICE_ID,
        model_id="eleven_multilingual_v2",
        text=text,
    )

    save(audio, output_path)
    return output_path
