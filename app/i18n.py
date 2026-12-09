"""Multilingual helpers that work fully offline (no LLM, no API).

The catalogue and FAQ are written in English. Customers write in English, Tamil, Hindi, or Tamil/Hindi in English
letters (Tanglish / Hinglish). This glossary turns their shopping and policy words into the English words the
store search and the FAQ index understand:

    english_terms("சிவப்பு பட்டுப் புடவை 3000க்குள்")   -> ['red', 'silk', 'saree']
    to_english("लाल साड़ी")                            -> 'लाल साड़ी red saree'
    price_limit("kurti 1500 se kam")                 -> 1500.0
    normalize_digits("SB१०००१")                       -> 'SB10001'

Matching rules: Tamil/Hindi words match at the START of a word, so suffixes are fine (சேலைகள், சேலையை, साड़ियाँ),
but a word in the middle of another word never matches. Latin (Tanglish/Hinglish) words match whole words only.
"""
from __future__ import annotations

import re

# english term(s)  ->  words customers use (Tamil script, Devanagari, Tanglish/Hinglish)
GLOSSARY: dict[str, list[str]] = {
    # ----------------------------------------------------------------- products
    "saree": ["சேலை", "புடவை", "புடவ", "சாரி", "साड़ी", "साडी", "साड़ि", "selai", "pudavai", "saadi", "saari", "sadi"],
    "kurti": ["குர்தி", "कुर्ती", "कुरती", "kurthi"],
    "kurta": ["குர்தா", "ஜிப்பா", "कुर्ता", "कुरता", "jibba"],
    "shirt": ["சட்டை", "ஷர்ட்", "शर्ट", "कमीज़", "कमीज", "sattai", "kameez", "kamij"],
    "tshirt": ["டி-ஷர்ட்", "டீஷர்ட்", "டி ஷர்ட்", "टी-शर्ट", "टीशर्ट", "टी शर्ट"],
    "jean": ["ஜீன்ஸ்", "பேண்ட்", "पैंट", "जींस", "पतलून", "jeens", "paint"],
    "dress": ["டிரஸ்", "கவுன்", "ड्रेस", "गाउन"],
    "top": ["டாப்ஸ்", "டாப்", "टॉप"],
    "jacket": ["ஜாக்கெட்", "ஸ்வெட்டர்", "जैकेट", "स्वेटर"],
    "shoe": ["ஷூ", "जूते", "जूता", "जूती", "joote", "joota", "juta"],
    "chappal sandal": ["சப்பல்", "சப்பல", "कोल्हापुरी", "चप्पल"],
    "sandal": ["சாண்டல்", "सैंडल"],
    "footwear": ["செருப்பு", "காலணி", "फुटवियर", "cheruppu", "seruppu"],
    "jhumka": ["ஜிமிக்கி", "ஜிமிக்க", "கம்மல்", "தோடு", "झुमके", "झुमका", "बाली", "jimikki", "kammal", "jhumke"],
    "watch": ["கடிகாரம்", "வாட்ச்", "घड़ी", "घडी", "ghadi", "gadi"],
    "bag": ["ஹேண்ட்பேக்", "பேக்", "बैग", "थैला", "पर्स", "purse"],
    "innerwear": ["உள்ளாடை", "अंडरवियर", "बनियान", "baniyan"],
    "sock": ["சாக்ஸ்", "मोज़े", "मोजे", "moze"],
    # ----------------------------------------------------------------- who
    "kids": ["குழந்தை", "பிள்ளை", "குட்டி", "बच्चे", "बच्चों", "बच्चा", "बच्ची", "kuzhandhai", "kuzhanthai", "bacche",
             "bachhe", "baccha"],
    "women": ["பெண்", "மகளிர்", "லேடீஸ்", "महिला", "लड़की", "लड़कियों", "औरत", "लेडीज़", "लेडीज", "ponnu", "ponnunga",
              "ladkiyon", "ladki", "mahila", "aurat"],
    "men": ["ஆண்கள", "ஆண்களு", "ஜென்ட்ஸ்", "पुरुष", "लड़के", "लड़कों", "आदमी", "जेंट्स", "aambalai", "aangal",
            "ladke", "ladkon", "purush", "aadmi"],
    # ----------------------------------------------------------------- colours
    "black": ["கருப்பு", "கறுப்பு", "काला", "काली", "काले", "karuppu", "kaala", "kaali", "kale"],
    "white": ["வெள்ளை", "सफेद", "सफ़ेद", "vellai", "safed"],
    "red": ["சிவப்பு", "சிகப்பு", "लाल", "sivappu", "sigappu", "laal", "lal"],
    "blue": ["நீலம்", "நீல", "नीला", "नीली", "नीले", "neelam", "neela", "neeli", "neele"],
    "green": ["பச்சை", "हरा", "हरी", "हरे", "pachai", "pacha", "hara", "hare"],
    "yellow": ["மஞ்சள்", "पीला", "पीली", "पीले", "manjal", "peela", "peeli", "peele"],
    "pink": ["இளஞ்சிவப்பு", "ரோஸ்", "पिंक", "गुलाबी", "gulabi"],
    "maroon": ["மெரூன்", "मैरून", "मरून"],
    "gold": ["தங்க", "गोल्डन", "सुनहरा", "सुनहरी", "thanga", "sunehra", "sunehri"],
    "silver": ["சில்வர்", "चांदी", "सिल्वर", "chandi"],
    "brown": ["பழுப்பு", "ப்ரவுன்", "भूरा", "भूरी", "bhura"],
    "grey": ["சாம்பல்", "ग्रे", "स्लेटी"],
    # ----------------------------------------------------------------- occasions / fabric
    "festive wedding": ["கல்யாண", "திருமண", "शादी", "विवाह", "kalyanam", "kalyana", "shaadi", "shadi", "vivah"],
    "festive diwali": ["தீபாவளி", "दिवाली", "दीपावली", "deepavali", "deepawali"],
    "festive pongal": ["பொங்கல்", "pongal"],
    "festive": ["பண்டிகை", "விசேஷ", "त्योहार", "त्यौहार", "tyohar", "pandigai"],
    "party": ["பார்ட்டி", "पार्टी"],
    "office": ["ஆபீஸ்", "அலுவலக", "ऑफिस", "दफ्तर", "aapis", "daftar"],
    "cotton": ["பருத்தி", "காட்டன்", "सूती", "कॉटन", "sooti"],
    "silk": ["பட்டு", "சில்க்", "रेशम", "रेशमी", "सिल्क", "pattu", "resham", "reshmi"],
    "new": ["புதிய", "புது", "नया", "नई", "नए", "pudhu", "puthu", "naya", "nayi"],
    # ----------------------------------------------------------------- policies (FAQ)
    "refund": ["ரீஃபண்ட்", "ரீபண்ட்", "பணம் திரும்ப", "காசு திரும்ப", "रिफंड", "रिफ़ंड", "पैसे वापस", "पैसा वापस",
               "paisa wapas", "paise wapas", "paisa vapas", "kaasu thirumba", "panam thirumba"],
    "return": ["ரிட்டர்ன்", "திருப்பி அனுப்ப", "திருப்பி கொடு", "रिटर्न", "लौटा", "वापस कर", "wapas karna",
               "vapas karna", "thiruppi"],
    "exchange": ["எக்ஸ்சேஞ்ச்", "மாற்ற", "बदल", "एक्सचेंज", "badalna", "badal", "maathanum", "mathanum"],
    "cancel": ["கேன்சல்", "ரத்து", "कैंसल", "कैन्सल", "रद्द", "radd"],
    "delivery shipping": ["டெலிவரி", "ஷிப்பிங்", "डिलीवरी", "डिलिवरी", "शिपिंग", "पहुँच", "पहुंच"],
    "charges fee": ["கட்டணம்", "சார்ஜ்", "शुल्क", "चार्ज", "kattanam"],
    "free": ["இலவச", "ஃப்ரீ", "फ्री", "मुफ्त", "मुफ़्त", "muft", "ilavasam"],
    "how long days": ["எத்தனை நாள்", "எத்தனை நாட்கள்", "எவ்வளவு நாள்", "कितने दिन", "कितना समय", "kitne din",
                      "ethana naal", "evlo naal", "evvalavu naal", "kitna time"],
    "payment pay": ["பணம் செலுத்த", "பேமெண்ட்", "भुगतान", "पेमेंट"],
    "cash on delivery cod": ["கேஷ் ஆன் டெலிவரி", "கையில் பணம்", "कैश ऑन डिलीवरी", "नकद", "नकद भुगतान"],
    "upi": ["யுபிஐ", "यूपीआई", "gpay", "phonepe"],
    "size": ["சைஸ்", "அளவு", "साइज़", "साइज", "नाप", "naap", "alavu"],
    "wash care": ["துவை", "சலவை", "धोना", "धोएं", "धुलाई", "dhona", "thuvaikka"],
    "track": ["ட்ராக்", "டிராக்", "எங்க இருக்கு", "ट्रैक", "कहाँ है", "कहां है", "enga irukku", "kahan hai"],
    "order": ["ஆர்டர்", "ऑर्डर", "आर्डर"],
    "privacy data safe": ["தனியுரிமை", "பாதுகாப்ப", "गोपनीयता", "प्राइवेसी", "सुरक्षित"],
    "otp": ["ஓடிபி", "ओटीपी"],
    "invoice bill": ["இன்வாய்ஸ்", "பில்", "बिल", "इनवॉइस", "रसीद"],
    "damaged defective": ["கிழிந்த", "கிழிஞ்ச", "சேதம்", "டேமேஜ்", "உடைந்த", "फटा", "फटी", "खराब", "टूटा", "टूटी",
                          "kizhinja", "kizhinju", "phata", "phati", "kharab", "toota"],
    "wrong": ["தவறான", "வேற", "गलत", "galat"],
    "contact support": ["தொடர்பு", "संपर्क", "sampark"],
}

_DIGITS = str.maketrans("०१२३४५६७८९௦௧௨௩௪௫௬௭௮௯", "01234567890123456789")
_NATIVE = re.compile(r"[஀-௿ऀ-ॿ]")


def normalize_digits(text: str) -> str:
    """Devanagari (०-९) and Tamil (௦-௯) digits -> 0-9."""
    return str(text).translate(_DIGITS)


def _compile() -> list[tuple[str, re.Pattern]]:
    out = []
    for english, words in GLOSSARY.items():
        native = [re.escape(w) for w in words if _NATIVE.search(w)]
        latin = [re.escape(w) for w in words if not _NATIVE.search(w)]
        parts = []
        if native:     # at the start of a word (Tamil / Hindi add suffixes); words are separated by spaces/punctuation
            parts.append(r"(?:^|(?<=[\s,.!?;:()\"'/]))(?:" + "|".join(native) + ")")
        if latin:
            parts.append(r"\b(?:" + "|".join(latin) + r")\b")
        out.append((english, re.compile("|".join(parts), re.I)))
    return out


_PATTERNS = _compile()


def english_terms(text: str, primary: bool = False) -> list[str]:
    """English store/FAQ words for the Tamil / Hindi / Tanglish / Hinglish words in text (in glossary order).
    primary=True gives only the first (catalogue) word of each entry - what product search needs."""
    text = normalize_digits(text or "")
    found: list[str] = []
    for english, pattern in _PATTERNS:
        if pattern.search(text):
            for w in english.split()[:1] if primary else english.split():
                if w not in found:
                    found.append(w)
    return found


def to_english(text: str) -> str:
    """The original text plus the English words it means - safe to feed to keyword search or embeddings."""
    text = normalize_digits(text or "")
    extra = [w for w in english_terms(text) if not re.search(rf"\b{re.escape(w)}\b", text, re.I)]
    return f"{text} {' '.join(extra)}".strip() if extra else text


# Tanglish / Hinglish words that carry no product meaning ("enakku karuppu tshirt venum" -> "black tshirt")
FILLER = {
    "enakku", "enaku", "ennaku", "venum", "vendum", "veenum", "kaatu", "kaatunga", "kaattunga", "kudunga", "pannunga",
    "irukka", "iruka", "irukku", "iruku", "oru", "rendu", "nalla", "romba", "konjam", "da", "ma", "pa", "ah", "la",
    "ku", "kku", "ukku", "vaanga", "vaangu", "sollunga", "please", "pls",
    "mujhe", "muje", "chahiye", "chaiye", "dikhao", "dikhaiye", "dikha", "dijiye", "do", "ke", "liye", "ka", "ki",
    "ko", "ek", "do", "acha", "accha", "achha", "wala", "wali", "wale", "hai", "hain", "kuch", "koi", "mere", "meri",
    "mera", "bhai", "ji", "se", "kam", "tak", "andar",
}


def search_query(text: str) -> str:
    """Product-search query from any language: catalogue words only, no price phrase, no filler.
    'enakku karuppu tshirt 999kku keela venum' -> 'black tshirt'. Plain English comes back unchanged
    (apart from the price phrase, which becomes max_price)."""
    text = strip_price(normalize_digits(text or ""))
    terms = english_terms(text, primary=True)
    if not terms and not _NATIVE.search(text):
        return text.strip()
    rest = text
    for _, pattern in _PATTERNS:
        rest = pattern.sub(" ", rest)
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9-]*", rest) if w.lower() not in FILLER]
    out: list[str] = []
    for w in terms + words:
        if w.lower() not in (x.lower() for x in out):
            out.append(w)
    return " ".join(out)


# ----------------------------------------------------------------------------- price limits
_NUM = r"(\d{1,3}(?:,\d{2,3})+|\d{2,7})"
_PRICE_PATTERNS = [
    re.compile(r"(?:under|below|less than|within|upto|up to|max(?:imum)?|budget(?: of| is)?|not more than)\s*"
               r"(?:rs\.?|₹|inr|rupees)?\s*" + _NUM, re.I),
    re.compile(_NUM + r"\s*(?:rs\.?|₹|rupees|ரூபாய்|ரூ\.?|रुपये|रुपए|रु\.?)?\s*"
               r"(?:or less|and below|max|"
               r"க்குள்|க்குள|க்கு\s*கீழ்|க்கு\s*கம்மி|குள்ள|க்குள்ள|"
               r"से\s*कम|के\s*अंदर|के\s*नीचे|तक|"
               r"se\s*kam|ke\s*andar|ke\s*neeche|tak|kulla|kkulla|ku\s*kulla|kku\s*keela|kku\s*kammi)", re.I),
]


def strip_price(text: str) -> str:
    """Remove the 'under ₹1500' / '1500க்குள்' / '1500 से कम' part (and a stray ₹/Rs) from text."""
    text = normalize_digits(text or "")
    for pattern in _PRICE_PATTERNS:
        text = pattern.sub(" ", text)
    return re.sub(r"\s+", " ", re.sub(r"(?:₹|\brs\.?(?=\s|$))", " ", text, flags=re.I)).strip()


def price_limit(text: str) -> float | None:
    """'under ₹1500', '1500க்குள்', '1500 से कम', 'kurti 1500 se kam' -> 1500.0 (None if no limit is mentioned)."""
    text = normalize_digits(text or "")
    for pattern in _PRICE_PATTERNS:
        m = pattern.search(text)
        if m:
            return float(m.group(1).replace(",", ""))
    return None


# ----------------------------------------------------------------------------- script / reply style
TAMIL_SCRIPT = re.compile(r"[஀-௿]")
DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def reply_style(text: str, language: str) -> str:
    """en | ta | hi (native script) | ta-Latn (Tanglish) | hi-Latn (Hinglish): how the customer writes."""
    if language == "ta" and not TAMIL_SCRIPT.search(text or "") and re.search(r"[A-Za-z]", text or ""):
        return "ta-Latn"
    if language == "hi" and not DEVANAGARI.search(text or "") and re.search(r"[A-Za-z]", text or ""):
        return "hi-Latn"
    return language if language in {"en", "ta", "hi"} else "en"


STYLE_INSTRUCTION = {
    "en": "Reply in simple English.",
    "ta": "Reply in Tamil, in Tamil script (தமிழ்). Keep product names, sizes, prices (₹), order IDs and ticket "
          "IDs exactly as they are.",
    "hi": "Reply in Hindi, in Devanagari script (हिन्दी). Keep product names, sizes, prices (₹), order IDs and "
          "ticket IDs exactly as they are.",
    "ta-Latn": "The customer writes Tamil in English letters (Tanglish). Reply the same way - Tamil in English "
               "letters, e.g. 'Ungalukku indha kurti romba nalla irukkum!'. Do not use Tamil script.",
    "hi-Latn": "The customer writes Hindi in English letters (Hinglish). Reply the same way - Hindi in English "
               "letters, e.g. 'Aapke liye yeh kurti perfect rahegi!'. Do not use Devanagari.",
}
