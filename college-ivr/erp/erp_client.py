# erp/erp_client.py

# =========================
# FAKE ERP DATABASE
# =========================
ERP_FAKE_DB = {
    "course_fee": {
        "aiml": "AI ML course fees: 50,000 INR",
        "ai ml": "AI ML course fees: 50,000 INR",
        "IIM": "AI ML course fees: 50,000 INR",
        "data science": "Data Science course fees: 60,000 INR",
        "default": "Course fees range from 50,000 to 60,000 INR depending on the program."
    },

    "admission_start": {
        "aiml": "AI ML admission starts on 30 June 2026",
        
        "default": "Admissions start on 30 June 2026 for all courses."
    },

    "hostel_info": {
        "boys": "Boys hostel fee: 80,000 INR per year. Includes food and accommodation.",
        "girls": "Girls hostel fee: 85,000 INR per year. Includes food and accommodation.",
        "default": "Hostel is available for both boys and girls. Annual fees range between 80,000 and 85,000 INR including mess."
    }
}

# =========================
# INTENT KEYWORDS
# =========================
INTENT_KEYWORDS = {
    "course_fee": [
        "fee", "fees", "course fee", "tuition",
        "fees amount", "how much fee"
    ],

    "admission_start": [
        "admission", "start date", "admission begins",
        "admission start", "when admission"
    ],

    "hostel_info": [
        "hostel", "hostel fee", "accommodation",
        "stay", "hostel charges", "room rent",
        "boys hostel", "girls hostel", "mess facility"
    ]
}

# =========================
# STRONG NORMALIZATION LAYER
# =========================
def normalize_text(text: str) -> str:
    if not text:
        return ""

    text = text.lower().strip()

    replacements = {
        # ===== AIML STT errors =====
        "aiml": "aiml",
        "ai ml": "aiml",
        "a i ml": "aiml",
        "iiml": "aiml",
        "aml": "aiml",
        "email course": "aiml course",

        # ===== hostel Kannada / Hinglish =====
        "hostel fee eshtu": "hostel fee",
        "hostel charges eshtu": "hostel fee",
        "nange hostel beku": "hostel accommodation",
        "hostel ideya": "hostel available",
        "stay facility ideya": "hostel available",
        "room rent eshtu": "hostel fee",

        # ===== fees Kannada / Hinglish =====
        "fees eshtu": "course fee",
        "college fee eshtu": "course fee",
        "tuition fee eshtu": "course fee",

        # ===== admission Kannada / Hinglish =====
        "admission yavaga": "admission start",
        "admission start yavaga": "admission start",
        "apply madbahuda": "admission process",
    }

    for k, v in replacements.items():
        if k in text:
            text = text.replace(k, v)

    return text


# =========================
# INTENT DETECTION
# =========================
def detect_intent(text: str):
    text = normalize_text(text)

    for intent, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            if kw in text:
                return intent

    return None


# =========================
# ENTITY EXTRACTION
# =========================
def extract_entity(text: str):
    text = normalize_text(text)

    # courses
    if "aiml" in text:
        return "aiml"
    if "data science" in text:
        return "data science"

    # hostel types
    if "boys" in text:
        return "boys"
    if "girls" in text:
        return "girls"

    return None


# =========================
# ERP QUERY ENGINE
# =========================
def query_erp(intent: str, text: str):
    if not intent:
        return None

    text = normalize_text(text)
    db = ERP_FAKE_DB.get(intent, {})

    entity = extract_entity(text)

    # 1️⃣ entity match
    if entity and entity in db:
        return db[entity]

    # 2️⃣ fallback default
    if "default" in db:
        return db["default"]

    return None