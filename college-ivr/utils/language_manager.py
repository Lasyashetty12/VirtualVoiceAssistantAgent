# Supported languages
SUPPORTED_LANGS = {
    "en": "English",
    "hi": "Hindi",
    "kn": "Kannada",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "ml": "Malayalam",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "mr": "Marathi",
    "or": "Odia",
    "as": "Assamese",
    "ur": "Urdu",
    "ne": "Nepali",
}

# Global override (None = auto)
CURRENT_LANG_OVERRIDE = None


def set_language(lang_code):
    global CURRENT_LANG_OVERRIDE
    if lang_code in SUPPORTED_LANGS:
        CURRENT_LANG_OVERRIDE = lang_code


def clear_override():
    global CURRENT_LANG_OVERRIDE
    CURRENT_LANG_OVERRIDE = None


def get_final_language(detected_lang):
    """
    Decide which language to use:
    - If user selected manually -> use override
    - else use detected language
    """
    if CURRENT_LANG_OVERRIDE:
        return CURRENT_LANG_OVERRIDE

    if detected_lang in SUPPORTED_LANGS:
        return detected_lang

    return "en"
