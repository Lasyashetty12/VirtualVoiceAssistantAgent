# llm/llm_engine.py
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from erp.erp_client import detect_intent, query_erp

MODEL_NAME = "google/mt5-base"  # multilingual
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

SUPPORTED_LANGS = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "bn": "Bengali",
    "gu": "Gujarati",
    "pa": "Punjabi"
}

def build_prompt(user_text, lang="en"):
    lang_name = SUPPORTED_LANGS.get(lang, "English")
    return (
        f"You are a college admission IVR assistant. "
        f"Answer the user's question clearly and briefly in {lang_name}.\n\n"
        f"Question: {user_text}\nAnswer concisely in {lang_name}:"
    )

def generate_response(user_text, lang="en"):
    if not user_text or len(user_text.strip()) < 3:
        return "Sorry, I could not understand your question. Please repeat."

    # ERP first
    intent = detect_intent(user_text)
    erp_answer = query_erp(intent, user_text) if intent else None
    if erp_answer:
        return erp_answer

    # LLM fallback
    if lang not in SUPPORTED_LANGS:
        lang = "en"

    prompt = build_prompt(user_text, lang)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            no_repeat_ngram_size=3
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    if not response:
        return "Sorry, I could not understand your question. Please repeat."
    return response
