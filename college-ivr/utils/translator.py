import os
import re

from deep_translator import GoogleTranslator

# Supported language codes mapping
LANG_MAP = {
    "en": "en",
    "hi": "hi",
    "kn": "kn",
    "ta": "ta",
    "te": "te",
    "bn": "bn",
    "ml": "ml",
    "gu": "gu",
    "pa": "pa",
    "mr": "mr",
    "or": "or",
    "as": "as",
    "ur": "ur",
    "ne": "ne",
}

QUERY_NORMALIZER_MODEL = os.getenv("QUERY_NORMALIZER_MODEL", "google/flan-t5-base")
_QUERY_NORMALIZER_TOKENIZER = None
_QUERY_NORMALIZER_MODEL = None

COMMON_EN_WORDS = {
    "what", "when", "where", "which", "who", "how", "much", "many", "is", "are", "the", "for", "in",
    "and", "to", "of", "a", "an", "course", "admission", "fee", "fees", "eligibility", "criteria",
    "duration", "hostel", "start", "date", "process", "details", "information",
}


def translate_text(text: str, source_lang: str = "auto", target_lang: str = "en") -> str:
    """
    Generic translator function using Google Translate.
    """

    try:
        if not text or len(text.strip()) == 0:
            return text

        source = LANG_MAP.get(source_lang, "auto")
        target = LANG_MAP.get(target_lang, "en")

        if source == target:
            return text

        translated = GoogleTranslator(source=source, target=target).translate(text)
        return translated if translated else text

    except Exception as e:
        print("Translation Error:", e)
        return text


def _basic_text_cleanup(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _get_query_normalizer():
    global _QUERY_NORMALIZER_TOKENIZER, _QUERY_NORMALIZER_MODEL
    if _QUERY_NORMALIZER_TOKENIZER is not None and _QUERY_NORMALIZER_MODEL is not None:
        return _QUERY_NORMALIZER_TOKENIZER, _QUERY_NORMALIZER_MODEL

    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        _QUERY_NORMALIZER_TOKENIZER = AutoTokenizer.from_pretrained(QUERY_NORMALIZER_MODEL)
        _QUERY_NORMALIZER_MODEL = AutoModelForSeq2SeqLM.from_pretrained(QUERY_NORMALIZER_MODEL)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _QUERY_NORMALIZER_MODEL.to(device)
        _QUERY_NORMALIZER_MODEL.eval()
        return _QUERY_NORMALIZER_TOKENIZER, _QUERY_NORMALIZER_MODEL
    except Exception:
        return None, None


def _normalize_noisy_query_to_english(raw_text: str, rough_english: str, src_lang: str) -> str:
    """
    Generic normalization for noisy multilingual STT queries.
    Uses a local LLM to produce a clean English query for any language.
    """
    def _is_good_english_candidate(text: str) -> bool:
        if not text:
            return False
        t = text.strip()
        if len(t) < 5:
            return False
        if re.search(r"\b(final|answer|output|english)\b", t, flags=re.IGNORECASE):
            return False
        # Require meaningful Latin letters for English output.
        if len(re.findall(r"[A-Za-z]", t)) < 3:
            return False
        return True

    def _is_noisy_english(text: str) -> bool:
        if not text:
            return True
        words = re.findall(r"[A-Za-z]+", text.lower())
        if len(words) < 2:
            return True
        unknown = 0
        for w in words:
            if w in COMMON_EN_WORDS:
                continue
            if len(w) <= 2:
                continue
            unknown += 1
        return (unknown / max(len(words), 1)) >= 0.5

    def _extract_course(text: str) -> str | None:
        t = text.lower()
        if re.search(r"\b(cse|cs|computer\s+science)\b|சியசி|சி\s*எஸ்\s*இ|सीएसई|ಸಿ\s*ಎಸ್\s*ಇ", t):
            return "CSE"
        if re.search(r"\b(ece)\b|ஈசிஇ|इसीई|ಇಸಿಇ", t):
            return "ECE"
        if re.search(r"\b(aiml|ai\s*ml|ai/ml)\b|ஏஐ|ಐಎಂಎಲ್|एआईएमएल", t):
            return "AIML"
        if re.search(r"\b(data\s*science|ds)\b|டேட்டா\s*சயின்ஸ்|डेटा\s*साइंस|ಡೇಟಾ\s*ಸೈನ್ಸ್", t):
            return "Data Science"
        return None

    def _infer_intent(text: str) -> str | None:
        t = text.lower()
        if re.search(r"eligib|criteria|qualification|ತಕுதி|தகுதி|எலிஜி|இவிஜி|बिरिट|योग्यता|ಅರ್ಹತೆ", t):
            return "course_eligibility"
        if re.search(r"\bfee|fees|tuition|cost|கட்டணம்|பீஸ்|फीस|ಶುಲ್ಕ|ಫೀಸ್", t):
            return "course_fee"
        if re.search(r"duration|how long|years|semester|காலம்|எத்தனை ஆண்டு|अवधि|कितने साल|ಅವಧಿ", t):
            return "course_duration"
        if re.search(r"admission|apply|application|start date|when.*start|சேர்க்கை|அட்மிஷன்|प्रवेश|अडमिशन|ಪ್ರವೇಶ", t):
            return "admission_start"
        if re.search(r"hostel|accommodation|mess|stay|ஹாஸ்டல்|होस्टल|ವಸತಿ|ಹಾಸ್ಟೆಲ್", t):
            return "hostel_info"
        return None

    def _template_question(intent: str | None, course: str | None) -> str | None:
        if intent == "course_eligibility":
            return f"What is the eligibility criteria for {course} course?" if course else "What is the course eligibility criteria?"
        if intent == "course_fee":
            return f"What is the fee for {course} course?" if course else "What is the course fee?"
        if intent == "course_duration":
            return f"What is the duration of {course} course?" if course else "What is the course duration?"
        if intent == "admission_start":
            return "When does admission start?"
        if intent == "hostel_info":
            return "Please share hostel details and fees."
        return None

    tokenizer, model = _get_query_normalizer()
    if tokenizer is None or model is None:
        return rough_english or raw_text

    try:
        import torch

        prompt = (
            "You are correcting noisy multilingual speech-to-text from a college admission IVR.\n"
            "Generate one clean, natural English sentence that preserves the original meaning.\n"
            "Fix distorted words, mixed-language tokens, and punctuation.\n"
            "Do not add extra facts. Output only the final English sentence.\n\n"
            f"Source language code: {src_lang}\n"
            f"Raw text: {raw_text}\n"
            f"Rough translation: {rough_english}\n\n"
            "Final English:"
        )

        device = next(model.parameters()).device
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=False,
                no_repeat_ngram_size=3,
            )
        normalized = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        normalized = re.sub(r"^(final english|answer|output)\s*:\s*", "", normalized, flags=re.IGNORECASE).strip()
        if _is_good_english_candidate(normalized) and not _is_noisy_english(normalized):
            return normalized
        if _is_good_english_candidate(rough_english) and not _is_noisy_english(rough_english):
            return rough_english
        intent = _infer_intent(f"{raw_text} {rough_english}")
        course = _extract_course(f"{raw_text} {rough_english}")
        templated = _template_question(intent, course)
        if templated:
            return templated
        return raw_text
    except Exception:
        intent = _infer_intent(f"{raw_text} {rough_english}")
        course = _extract_course(f"{raw_text} {rough_english}")
        templated = _template_question(intent, course)
        if templated:
            return templated
        return rough_english if rough_english else raw_text


def to_english(text: str, src_lang: str) -> str:
    """Convert any Indian language to English"""
    text = _basic_text_cleanup(text)
    rough = translate_text(text, source_lang=src_lang, target_lang="en")
    if src_lang == "en":
        return rough
    return _normalize_noisy_query_to_english(text, rough, src_lang)


def from_english(text: str, target_lang: str) -> str:
    """Convert English to target Indian language"""
    return translate_text(text, source_lang="en", target_lang=target_lang)
