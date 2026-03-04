import os
import traceback
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

from llm.llm_engine_en import generate_response
from stt.whisper_stt import stt_indian_ivr
from tts.elevenlabs_tts import text_to_speech
from utils.audio_utils import preprocess_audio
from utils.language_manager import clear_override, get_final_language, set_language
from utils.translator import from_english, to_english

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "audio" / "input"
OUTPUT_DIR = BASE_DIR / "audio" / "output"
ALLOWED_LANGS = {
    "en",
    "hi",
    "kn",
}

app = Flask(__name__, template_folder="templates", static_folder="static")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/audio/output/<path:filename>")
def serve_output_audio(filename: str):
    return send_from_directory(OUTPUT_DIR, filename)


def _to_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _run_assistant(user_text: str, source_lang: str, requested_lang: str, include_audio: bool = False):
    user_text_en = to_english(user_text, source_lang)
    response_en = generate_response(user_text_en, lang="en")

    if requested_lang in ALLOWED_LANGS:
        set_language(requested_lang)
    else:
        clear_override()

    final_lang = get_final_language(source_lang)
    final_response = response_en if final_lang == "en" else from_english(response_en, final_lang)

    audio_url = None
    tts_error = None
    if include_audio:
        try:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            audio_name = f"agent_{uuid.uuid4().hex}.wav"
            audio_path = str(OUTPUT_DIR / audio_name)
            generated_path = text_to_speech(final_response, lang=final_lang, output_path=audio_path)
            generated_name = Path(generated_path).name
            audio_url = f"/audio/output/{generated_name}"
        except Exception as exc:
            # Keep response usable even when TTS is unavailable.
            audio_url = None
            tts_error = str(exc)

    return {
        "response_text": final_response,
        "response_language": final_lang,
        "audio_url": audio_url,
        "tts_error": tts_error,
    }


@app.route("/api/text", methods=["POST"])
def text_assistant():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    requested_lang = (payload.get("language") or "en").lower()
    include_audio = _to_bool(payload.get("include_audio"), default=False)

    if not text:
        return jsonify({"error": "Please enter a message."}), 400

    if requested_lang not in ALLOWED_LANGS:
        requested_lang = "en"

    detected_lang = requested_lang if requested_lang in ALLOWED_LANGS else "en"
    result = _run_assistant(text, detected_lang, requested_lang, include_audio=include_audio)

    return jsonify(
        {
            "transcript": text,
            "detected_language": detected_lang,
            **result,
        }
    )


@app.route("/api/assistant", methods=["POST"])
def voice_assistant():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded."}), 400

    audio_file = request.files["audio"]
    requested_lang = (request.form.get("language") or "en").lower()
    include_audio = _to_bool(request.form.get("include_audio"), default=False)
    if requested_lang not in ALLOWED_LANGS:
        requested_lang = "en"

    INPUT_DIR.mkdir(parents=True, exist_ok=True)

    suffix = Path(audio_file.filename or "input.webm").suffix or ".webm"
    raw_path = INPUT_DIR / f"recording_{uuid.uuid4().hex}{suffix}"
    processed_path = None

    try:
        audio_file.save(raw_path)

        processed_path = preprocess_audio(str(raw_path))
        transcript, detected_lang = stt_indian_ivr(processed_path, preferred_lang=requested_lang)

        if detected_lang == "retry" or not transcript:
            return jsonify({"error": "Could not transcribe audio. Please try again."}), 400

        result = _run_assistant(
            transcript,
            detected_lang,
            requested_lang,
            include_audio=include_audio,
        )

        return jsonify(
            {
                "transcript": transcript,
                "detected_language": detected_lang,
                **result,
            }
        )
    except Exception:
        return (
            jsonify(
                {
                    "error": "Internal server error while processing request.",
                    "details": traceback.format_exc(),
                }
            ),
            500,
        )
    finally:
        try:
            if raw_path.exists():
                raw_path.unlink()
        except OSError:
            pass
        try:
            if processed_path and Path(processed_path).exists():
                Path(processed_path).unlink()
        except OSError:
            pass


if __name__ == "__main__":
    debug = _to_bool(os.getenv("FLASK_DEBUG"), default=False)
    app.run(host="0.0.0.0", port=5000, debug=debug, use_reloader=False)
