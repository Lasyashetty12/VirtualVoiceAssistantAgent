import os
import re
from collections import defaultdict

import requests
from langdetect import DetectorFactory, detect_langs

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
LOCAL_WHISPER_MODEL_SIZE = os.getenv("LOCAL_WHISPER_MODEL_SIZE", "small")

# Fix seed for consistent langdetect results
DetectorFactory.seed = 0

# Supported language codes (English + major Indian languages)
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

# Script ranges for strong language hints.
SCRIPT_HINTS = {
    "hi": [(0x0900, 0x097F)],  # Devanagari (Hindi/Marathi/Nepali)
    "mr": [(0x0900, 0x097F)],
    "ne": [(0x0900, 0x097F)],
    "bn": [(0x0980, 0x09FF)],
    "pa": [(0x0A00, 0x0A7F)],
    "gu": [(0x0A80, 0x0AFF)],
    "or": [(0x0B00, 0x0B7F)],
    "ta": [(0x0B80, 0x0BFF)],
    "te": [(0x0C00, 0x0C7F)],
    "kn": [(0x0C80, 0x0CFF)],
    "ml": [(0x0D00, 0x0D7F)],
    "ur": [(0x0600, 0x06FF)],
    "en": [(0x0041, 0x007A)],
}

# Acronym post-processing fixes
ACRONYM_FIX = {
    "IIM": "AIML",
    "CBSE": "CSE",
    "ECEE": "ECE",
}

# Lightweight post-correction for mixed Kannada+English romanized STT.
KAN_ENG_TOKEN_FIXES = {
    "batin": "batting",
    "bating": "batting",
    "battingg": "batting",
    "mach": "match",
    "mtch": "match",
    "wiket": "wicket",
    "wickett": "wicket",
    "filding": "fielding",
    "feelding": "fielding",
    "sariagi": "sariyagi",
    "sariyaagi": "sariyagi",
    "agthilla": "agtilla",
    "agtillaa": "agtilla",
    "illaa": "illa",
    "pandia": "pandya",
    "pandiya": "pandya",
}

KAN_ENG_PHRASE_FIXES = (
    (r"\bout\s+ad\s+mele\b", "out aadmele"),
    (r"\bout\s+aad\s+mele\b", "out aadmele"),
    (r"\bad\s+mele\b", "aadmele"),
    (r"\badmele\b", "aadmele"),
    (r"\badmela\b", "aadmele"),
    (r"\baad\s+mele\b", "aadmele"),
)

PROPER_NOUN_FIXES = {
    "pandya": "Pandya",
}

# Lazily loaded local whisper model
_LOCAL_WHISPER_MODEL = None
DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"
DEEPGRAM_BASE_PARAMS = {
    "model": "nova-3",
    "smart_format": "true",
    "punctuate": "true",
    "detect_language": "true",
    "multichannel": "false",
    "alternatives": "1",
    "utterances": "true",
    "numerals": "true",
    "custom_vocabulary": ["AIML", "CSE", "ECE", "ML", "AI"],
}


def _normalize_lang(code: str, default: str = "en") -> str:
    if not code:
        return default
    base = code.lower().split("-")[0]
    return LANG_MAP.get(base, default)


def _script_detect(transcript: str) -> str | None:
    if not transcript:
        return None

    counts = defaultdict(int)
    for ch in transcript:
        cp = ord(ch)
        for lang, ranges in SCRIPT_HINTS.items():
            for start, end in ranges:
                if start <= cp <= end:
                    counts[lang] += 1
                    break

    if not counts:
        return None

    top_lang, top_score = max(counts.items(), key=lambda item: item[1])
    # Need enough script signal to trust this path.
    if top_score < 3:
        return None

    # Resolve Devanagari ambiguity by preferring Hindi unless another strong vote exists.
    if top_lang in {"mr", "ne"}:
        return "hi"

    return top_lang


def _ensemble_lang_detect(transcript: str, dg_lang: str = None, dg_confidence: float = None) -> str:
    """
    Weighted language detection:
    1) Deepgram language + confidence
    2) Unicode script hints
    3) langdetect probabilities
    """
    scores = defaultdict(float)

    # Deepgram vote
    if dg_lang:
        n_dg = _normalize_lang(dg_lang)
        weight = 2.0
        if isinstance(dg_confidence, (float, int)):
            weight += max(0.0, min(float(dg_confidence), 1.0))
        scores[n_dg] += weight

    # Script vote (strong for Indic scripts)
    script_lang = _script_detect(transcript)
    if script_lang:
        scores[script_lang] += 3.0

    # Text-based probabilistic vote
    if transcript and len(transcript.strip()) >= 3:
        try:
            for cand in detect_langs(transcript):
                lang = _normalize_lang(cand.lang, default="")
                if lang:
                    scores[lang] += float(cand.prob)
        except Exception:
            pass

    if not scores:
        return "en"

    return max(scores.items(), key=lambda item: item[1])[0]


def _get_local_whisper_model():
    global _LOCAL_WHISPER_MODEL
    if _LOCAL_WHISPER_MODEL is not None:
        return _LOCAL_WHISPER_MODEL

    try:
        import whisper

        _LOCAL_WHISPER_MODEL = whisper.load_model(LOCAL_WHISPER_MODEL_SIZE)
        return _LOCAL_WHISPER_MODEL
    except Exception:
        return None


def _local_whisper_fallback(audio_path: str):
    model = _get_local_whisper_model()
    if model is None:
        return "", "retry"

    try:
        result = model.transcribe(
            audio_path,
            task="transcribe",
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=(
                "This is Indian college query audio. "
                "Transcribe exactly without translating."
            ),
            fp16=False,
        )
        text = (result.get("text") or "").strip()
        lang = _normalize_lang(result.get("language") or "en")
        if text:
            return text, lang
    except Exception:
        pass

    return "", "retry"


def _local_whisper_with_lang(audio_path: str, language: str | None):
    model = _get_local_whisper_model()
    if model is None:
        return "", "retry"

    try:
        kwargs = {
            "task": "transcribe",
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "initial_prompt": (
                "This is Indian college query audio. "
                "Transcribe exactly without translating."
            ),
            "fp16": False,
        }
        if language:
            kwargs["language"] = language
        result = model.transcribe(audio_path, **kwargs)
        text = (result.get("text") or "").strip()
        lang = _normalize_lang(language or result.get("language") or "en")
        if text:
            return text, lang
    except Exception:
        pass

    return "", "retry"


def _apply_acronym_fixes(transcript: str) -> str:
    words = transcript.split()
    words = [ACRONYM_FIX.get(w.upper(), w) for w in words]
    return " ".join(words)


def _post_correct_transcript(transcript: str, lang: str | None = None) -> str:
    """
    Post-process raw STT text for better readability in mixed Kannada+English speech.
    Keeps spoken tone while fixing common phonetic/tokenization errors.
    """
    if not transcript:
        return transcript

    text = re.sub(r"\s+", " ", transcript).strip()
    if not text:
        return text

    # Phrase-level repairs first to fix split/broken words.
    for pattern, replacement in KAN_ENG_PHRASE_FIXES:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # Token-level repairs.
    words = text.split(" ")
    fixed_words = []
    for word in words:
        # Preserve punctuation attached to tokens.
        m = re.match(r"^([^A-Za-z0-9]*)([A-Za-z0-9]+)([^A-Za-z0-9]*)$", word)
        if not m:
            fixed_words.append(word)
            continue
        prefix, core, suffix = m.groups()
        core_fixed = KAN_ENG_TOKEN_FIXES.get(core.lower(), core)
        core_fixed = PROPER_NOUN_FIXES.get(core_fixed.lower(), core_fixed)
        fixed_words.append(f"{prefix}{core_fixed}{suffix}")
    text = " ".join(fixed_words)

    # Normalize spacing around punctuation.
    text = re.sub(r"\s+([,.;!?])", r"\1", text)
    text = re.sub(r"([,.;!?])([^\s])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text).strip()

    # Ensure sentence casing and terminal punctuation.
    if text:
        text = text[0].upper() + text[1:]
    if text and text[-1] not in ".!?":
        text += "."

    return text


def _ai4bharat_fallback(audio_path: str, lang: str):
    try:
        from stt.AI4 import ai4bharat_stt

        fallback_text = ai4bharat_stt(audio_path, lang=lang)
        if fallback_text and len(fallback_text.strip()) > 2:
            return fallback_text.strip(), lang
    except Exception:
        pass

    return "", "retry"


def _extract_deepgram_result(result: dict):
    channel = result.get("results", {}).get("channels", [{}])[0]
    alternative = channel.get("alternatives", [{}])[0]
    transcript = (alternative.get("transcript") or "").strip()
    utterances = result.get("results", {}).get("utterances", [])
    if utterances:
        stitched = " ".join(u.get("transcript", "") for u in utterances).strip()
        if stitched:
            transcript = stitched
    dg_lang = channel.get("detected_language", "en")
    dg_conf = channel.get("language_confidence")
    return transcript, dg_lang, dg_conf


def _char_in_ranges(ch: str, ranges: list[tuple[int, int]]) -> bool:
    cp = ord(ch)
    for start, end in ranges:
        if start <= cp <= end:
            return True
    return False


def _score_candidate(transcript: str, expected_lang: str | None) -> float:
    """
    Heuristic score to reject gibberish for expected language.
    Higher is better.
    """
    if not transcript:
        return -1.0

    text = transcript.strip()
    if len(text) < 3:
        return -1.0

    score = 0.0
    score += min(len(text) / 20.0, 3.0)  # enough content

    if expected_lang and expected_lang in SCRIPT_HINTS:
        target_ranges = SCRIPT_HINTS.get(expected_lang, [])
        letters = [c for c in text if c.isalpha()]
        if letters:
            target_count = sum(1 for c in letters if _char_in_ranges(c, target_ranges))
            latin_count = sum(1 for c in letters if _char_in_ranges(c, SCRIPT_HINTS["en"]))
            target_ratio = target_count / len(letters)
            latin_ratio = latin_count / len(letters)
            score += target_ratio * 4.0
            if expected_lang != "en":
                score -= latin_ratio * 1.5
    else:
        # In auto mode, prefer candidates that show clear Indic script signal.
        letters = [c for c in text if c.isalpha()]
        if letters:
            indic_count = 0
            for c in letters:
                if any(
                    _char_in_ranges(c, ranges)
                    for lang, ranges in SCRIPT_HINTS.items()
                    if lang != "en"
                ):
                    indic_count += 1
            indic_ratio = indic_count / len(letters)
            score += indic_ratio * 1.2

    # Penalize noisy tokenization (too many 1-char tokens).
    tokens = text.split()
    if tokens:
        short_tokens = sum(1 for t in tokens if len(t) == 1)
        score -= (short_tokens / len(tokens)) * 1.5

    return score


def _deepgram_transcribe(audio_path: str, language: str | None = None):
    headers = {
        "Authorization": f"Token {DEEPGRAM_API_KEY}",
        "Content-Type": "audio/wav",
    }
    params = dict(DEEPGRAM_BASE_PARAMS)
    if language:
        # Fixed-language pass improves multilingual accuracy and consistency.
        params["detect_language"] = "false"
        params["language"] = language

    with open(audio_path, "rb") as audio_file:
        response = requests.post(
            DEEPGRAM_URL,
            headers=headers,
            params=params,
            data=audio_file,
            timeout=90,
        )

    if response.status_code != 200:
        return None, response.text
    return response.json(), None


def stt_indian_ivr(audio_path: str, preferred_lang: str | None = None):
    """
    Deepgram-first multilingual STT with robust fallback stack.
    Returns: (text, language)
    """
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) < 1000:
        return "", "retry"

    if not DEEPGRAM_API_KEY:
        # No API key: use local fallback directly.
        local_text, local_lang = _local_whisper_fallback(audio_path)
        if local_text:
            return _post_correct_transcript(_apply_acronym_fixes(local_text), local_lang), local_lang
        return "", local_lang

    try:
        candidates = []

        # Candidate 1: If caller knows expected language (website dropdown), use locked Deepgram pass.
        if preferred_lang and preferred_lang in LANG_MAP:
            forced_result, forced_err = _deepgram_transcribe(audio_path, language=preferred_lang)
            if forced_result is not None:
                forced_transcript, _, _ = _extract_deepgram_result(forced_result)
                forced_transcript = _apply_acronym_fixes(forced_transcript)
                candidates.append((forced_transcript, preferred_lang, "dg_forced"))
            elif forced_err:
                print(f"Deepgram forced-lang error ({preferred_lang}):", forced_err)

        # Candidate 2: Auto Deepgram detect.
        result, err_text = _deepgram_transcribe(audio_path)
        if result is None:
            print("Deepgram Error:", err_text)
        else:
            transcript, dg_lang, dg_conf = _extract_deepgram_result(result)
            lang = _ensemble_lang_detect(transcript, dg_lang=dg_lang, dg_confidence=dg_conf)
            if preferred_lang in LANG_MAP:
                lang = preferred_lang
            transcript = _apply_acronym_fixes(transcript)
            candidates.append((transcript, lang, "dg_auto"))

            # Candidate 3: second Deepgram pass in chosen language.
            second_result, _ = _deepgram_transcribe(audio_path, language=lang)
            if second_result is not None:
                second_transcript, _, _ = _extract_deepgram_result(second_result)
                second_transcript = _apply_acronym_fixes(second_transcript)
                candidates.append((second_transcript, lang, "dg_second"))

        # Candidate 4: local whisper with preferred language context.
        local_pref_text, local_pref_lang = _local_whisper_with_lang(audio_path, preferred_lang)
        if local_pref_text:
            candidates.append((local_pref_text, local_pref_lang, "whisper_pref"))

        # Candidate 5: local whisper generic.
        local_text, local_lang = _local_whisper_fallback(audio_path)
        if local_text:
            candidates.append((local_text, local_lang, "whisper_auto"))

        if candidates:
            expected = preferred_lang or None
            best = max(
                candidates,
                key=lambda item: _score_candidate(item[0], expected),
            )
            best_text, best_lang, best_src = best
            if best_text and len(best_text.strip()) > 2:
                final_text = _post_correct_transcript(best_text.strip(), best_lang)
                return final_text, best_lang

        # Fallback 1: AI4Bharat (for Indian-language resilience)
        fb_target_lang = preferred_lang if preferred_lang in LANG_MAP else "hi"
        fb_text, fb_lang = _ai4bharat_fallback(audio_path, fb_target_lang)
        if fb_text:
            return _post_correct_transcript(_apply_acronym_fixes(fb_text), fb_lang), fb_lang

        return "", "retry"

    except Exception as e:
        print("STT ERROR:", e)

        fb_text, fb_lang = _ai4bharat_fallback(audio_path, "hi")
        if fb_text:
            return _post_correct_transcript(_apply_acronym_fixes(fb_text), fb_lang), fb_lang

        local_text, local_lang = _local_whisper_fallback(audio_path)
        if local_text:
            return _post_correct_transcript(_apply_acronym_fixes(local_text), local_lang), local_lang

        return "", "retry"
