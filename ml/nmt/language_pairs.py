"""
Language pair definitions with priority for Indian languages
"""

INDIAN_LANGUAGE_PAIRS = {
    "en-hi": {"src": "eng_Latn", "tgt": "hin_Deva", "priority": 1},
    "hi-en": {"src": "hin_Deva", "tgt": "eng_Latn", "priority": 1},
    "en-bn": {"src": "eng_Latn", "tgt": "ben_Beng", "priority": 2},
    "bn-en": {"src": "ben_Beng", "tgt": "eng_Latn", "priority": 2},
    "en-te": {"src": "eng_Latn", "tgt": "tel_Telu", "priority": 2},
    "te-en": {"src": "tel_Telu", "tgt": "eng_Latn", "priority": 2},
    "en-ta": {"src": "eng_Latn", "tgt": "tam_Taml", "priority": 2},
    "ta-en": {"src": "tam_Taml", "tgt": "eng_Latn", "priority": 2},
    "en-mr": {"src": "eng_Latn", "tgt": "mar_Deva", "priority": 3},
    "mr-en": {"src": "mar_Deva", "tgt": "eng_Latn", "priority": 3},
    "en-gu": {"src": "eng_Latn", "tgt": "guj_Gujr", "priority": 3},
    "gu-en": {"src": "guj_Gujr", "tgt": "eng_Latn", "priority": 3},
    "en-kn": {"src": "eng_Latn", "tgt": "kan_Knda", "priority": 3},
    "kn-en": {"src": "kan_Knda", "tgt": "eng_Latn", "priority": 3},
    "en-ml": {"src": "eng_Latn", "tgt": "mal_Mlym", "priority": 3},
    "ml-en": {"src": "mal_Mlym", "tgt": "eng_Latn", "priority": 3},
    "en-pa": {"src": "eng_Latn", "tgt": "pan_Guru", "priority": 3},
    "pa-en": {"src": "pan_Guru", "tgt": "eng_Latn", "priority": 3},
    "en-ur": {"src": "eng_Latn", "tgt": "urd_Arab", "priority": 2},
    "ur-en": {"src": "urd_Arab", "tgt": "eng_Latn", "priority": 2},
}

LANGUAGE_CODE_MAP = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "te": "tel_Telu",
    "ta": "tam_Taml",
    "mr": "mar_Deva",
    "gu": "guj_Gujr",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "pa": "pan_Guru",
    "ur": "urd_Arab",
}


def get_nllb_language_code(lang_code: str) -> str:
    """Convert simple language code to NLLB format"""
    return LANGUAGE_CODE_MAP.get(lang_code, lang_code)


def get_language_pair_priority(src_lang: str, tgt_lang: str) -> int:
    """Get priority for a language pair (lower is higher priority)"""
    pair_key = f"{src_lang}-{tgt_lang}"
    pair_info = INDIAN_LANGUAGE_PAIRS.get(pair_key)
    return pair_info["priority"] if pair_info else 99
