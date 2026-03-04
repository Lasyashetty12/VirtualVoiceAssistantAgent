from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import json
import torch

MODEL_NAME = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32
)

PROMPT = """
You are an intent classifier for a college admission IVR.

Allowed intents:
- admission_start
- course_fee
- course_eligibility
- course_duration

Examples:
User: When does admission start?
Output: {"intent":"admission_start"}

User: admission kab shuru hota hai?
Output: {"intent":"admission_start"}

User: AIML course fee kya hai?
Output: {"intent":"course_fee"}

User: eligibility for AI ML?
Output: {"intent":"course_eligibility"}

Now classify:

User: {query}
Output:
"""

def flan_intent(text: str):
    prompt = PROMPT.format(query=text)

    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False
    )

    raw = tokenizer.decode(outputs[0], skip_special_tokens=True)

    try:
        result = json.loads(raw)
        result["source"] = "flan"
        return result
    except:
        return {
            "intent": "unknown",
            "source": "flan"
        }
