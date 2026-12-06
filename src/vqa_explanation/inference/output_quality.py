"""Describe script anomalies without changing generated text."""

import unicodedata

SCRIPT_PREFIXES = (
    "CJK", "HIRAGANA", "KATAKANA", "CYRILLIC", "HANGUL", "ARABIC", "HEBREW",
    "THAI", "DEVANAGARI",
)


def script_issues(text: str) -> dict:
    scripts = set()
    for character in text:
        if character.isalpha():
            name = unicodedata.name(character, "")
            if not name.startswith("LATIN"):
                script = next((prefix for prefix in SCRIPT_PREFIXES
                               if name.startswith(prefix)), name.split()[0] if name else "UNKNOWN")
                scripts.add(script)
    return {"non_latin_scripts": sorted(scripts), "replacement_character": "\ufffd" in text}


def output_warning(text: str, message: str) -> str:
    issues = script_issues(text)
    if issues["non_latin_scripts"]:
        message += " Đầu ra có chữ ngoài hệ Latin; cần kiểm tra nội dung tiếng Việt."
    if issues["replacement_character"]:
        message += " Đầu ra có ký tự thay thế; cần kiểm tra bản gốc."
    return message


def display_output_text(text, empty):
    """Keep malformed script out of answer fields; retain the original in details."""
    if not text:
        return empty
    issues = script_issues(text)
    if issues["non_latin_scripts"] or issues["replacement_character"]:
        return "Đầu ra có lỗi ký tự."
    return text


def latin_token_suppression(tokenizer, vocab_size):
    """Keep Latin text, punctuation and special tokens during demo generation."""
    if type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError("Require a positive model vocabulary size")
    special = set(tokenizer.all_special_ids)
    blocked = []
    for offset in range(0, vocab_size, 2048):
        ids = list(range(offset, min(offset + 2048, vocab_size)))
        texts = tokenizer.batch_decode(
            [[index] for index in ids], skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if len(texts) != len(ids):
            raise ValueError("Tokenizer returned an incomplete vocabulary batch")
        for token_id, text in zip(ids, texts, strict=True):
            if token_id not in special and (not text or "\ufffd" in text or any(
                char.isalpha() and not unicodedata.name(char, "").startswith("LATIN")
                for char in text
            )):
                blocked.append(token_id)
    if len(blocked) >= vocab_size - len(special):
        raise ValueError("Tokenizer has no usable Latin text tokens")
    return blocked
