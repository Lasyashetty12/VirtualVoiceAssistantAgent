from stt.whisper_stt import stt_indian_ivr
from tts.elevenlabs_tts import text_to_speech
from llm.llm_engine_en import generate_response
from utils.audio_utils import preprocess_audio

# 🔥 Translator functions
from utils.translator import to_english, from_english

# 🔥 Language manager (manual + auto detect)
from utils.language_manager import clear_override, get_final_language, set_language


def main():
    # ===============================
    # 🌐 LANGUAGE SELECTION MENU
    # ===============================
    print("\nSelect Language:")
    print("1. English")
    print("2. Hindi")
    print("3. Kannada")
    print("4. Tamil")
    print("5. Auto Detect")

    choice = input("Enter choice: ")

    if choice == "1":
        set_language("en")
        preferred_lang = "en"
    elif choice == "2":
        set_language("hi")
        preferred_lang = "hi"
    elif choice == "3":
        set_language("kn")
        preferred_lang = "kn"
    elif choice == "4":
        set_language("ta")
        preferred_lang = "ta"   
    else:
        clear_override()
        preferred_lang = None

    # ===============================
    # 🎧 INPUT AUDIO
    # ===============================
    input_file = "audio/input/tamil.wav"

    # Step 1: Clean audio
    clean_file = preprocess_audio(input_file)

    # ===============================
    # 🎙️ SPEECH TO TEXT
    # ===============================
    print("Transcribing...")
    user_text, detected_lang = stt_indian_ivr(clean_file, preferred_lang=preferred_lang)

    if detected_lang == "retry" or not user_text:
        print("User: Please repeat your question.")
        return

    print(f"User ({detected_lang}): {user_text}")

    # ===============================
    # 🔁 TRANSLATE USER → ENGLISH
    # ===============================
    user_text_en = to_english(user_text, detected_lang)
    print(f"User (EN): {user_text_en}")

    # ===============================
    # 🧠 LLM RESPONSE (ALWAYS ENGLISH)
    # ===============================
    print("Generating response...")
    response_en = generate_response(user_text_en, lang="en")

    print("Agent (EN):", response_en)

    # ===============================
    # 🌐 FINAL LANGUAGE DECISION
    # ===============================
    final_lang = get_final_language(detected_lang)

    # ===============================
    # 🔁 TRANSLATE BACK TO USER LANG
    # ===============================
    if final_lang == "en":
        final_response = response_en
    else:
        final_response = from_english(response_en, final_lang)

    print(f"Agent ({final_lang}): {final_response}")

    # ===============================
    # 🔊 TEXT TO SPEECH OUTPUT
    # ===============================
    audio_path = text_to_speech(final_response, lang=final_lang)
    print("Speech saved at:", audio_path)


# ===============================
# 🚀 ENTRY POINT
# ===============================
if __name__ == "__main__":
    main()
