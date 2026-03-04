import os

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from erp.erp_client import query_erp, detect_intent  # import ERP

# =========================
# MODEL CONFIG
# =========================
MODEL_NAME = os.getenv("LLM_MODEL_NAME", "google/flan-t5-small")
MAX_NEW_TOKENS = int(os.getenv("LLM_MAX_NEW_TOKENS", "64"))
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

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
    "pa": "Punjabi"
}

# =========================
# PROMPT BUILDER
# =========================
def build_prompt(user_text, lang="en"):
    lang_name = SUPPORTED_LANGS.get(lang, "English")

    return (
        f"You are a college IVR assistant.\n"
        f"Respond ONLY in {lang_name}. Do not use English unless user spoke English.\n"
        f"Keep answer short and clear.\n\n"
        f"User: {user_text}\n"
        f"Answer:"
    )

    return prompt

# =========================
# MAIN GENERATION FUNCTION
# =========================
def generate_response(user_text, lang="en"):
    if not user_text or len(user_text.strip()) < 3:
        return "Sorry, I could not understand your question. Please repeat."

    # 1️⃣ ERP check
    intent = detect_intent(user_text)
    erp_answer = query_erp(intent, user_text) if intent else None
    if erp_answer:
        return erp_answer

    # 2️⃣ LLM fallback
    if lang not in SUPPORTED_LANGS:
        lang = "en"

    prompt = build_prompt(user_text, lang)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            no_repeat_ngram_size=3
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    if not response:
        return "Sorry, I could not understand your question. Please repeat."

    return response
