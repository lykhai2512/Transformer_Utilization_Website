import json
import re
import unicodedata
from pathlib import Path

# ============================================================
# GLOBAL VARIABLE
# ============================================================

EMOJI_PATTERN = re.compile(
    r"("
    r"[\U0001F300-\U0001FAFF]"
    r"(?:\uFE0E|\uFE0F)?"
    r"(?:[\U0001F3FB-\U0001F3FF])?"
    r"|"
    r"[\u2600-\u27BF]"
    r"(?:\uFE0E|\uFE0F)?"
    r")"
)

REPEATED_LETTER_PATTERN = re.compile(
    r"([^\W\d_])\1{2,}",
    flags=re.UNICODE,
)

DEFAULT_TEENCODE_PATH = "../../data/teencode.json"

# ============================================================
# PREPROCESSING STEPS
# ============================================================

# Normalize unicode text to NFC forms
def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text)

# Convert text to lowercase
def lowercase(text: str) -> str:
    return text.lower()

# Normalize whitespace around emoji to retain it
def normalize_emoji_spacing(text: str) -> str:
    text = EMOJI_PATTERN.sub(r" \1 ", text)
    return text

# Remove repeated characters
def collapse_repeated_characters(text: str, max_repeats: int = 1) -> str:
    if max_repeats < 1:
        raise ValueError("max_repeats must be >= 1")

    pattern = re.compile(
        rf"([^\W\d_])\1{{{max_repeats},}}",
        flags=re.UNICODE,
    )

    return pattern.sub(
        lambda match: match.group(1) * max_repeats,
        text,
    )

# Normalize whitespace
def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

# ============================================================
# TEEN CODE PREPROCESSING
# ============================================================

# Loading teencode json dictionary
def load_teencode_dictionary(path: str | Path = DEFAULT_TEENCODE_PATH) -> dict[str, str]:
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)

    if not isinstance(mapping, dict):
        raise ValueError("Teen-code dictionary must be a JSON object.")

    return {
        str(key).lower(): str(value)
        for key, value in mapping.items()
    }

# Replacing teencode with whole text
def expand_teencode(text: str, dictionary: dict[str, str]) -> str:
    if not dictionary:
        return text

    # Split while preserving whitespace.
    tokens = re.split(r"(\s+)", text)

    output = []

    for token in tokens:
        if not token or token.isspace():
            output.append(token)
            continue

        # The text has already been lowercased.
        replacement = dictionary.get(token)

        if replacement is not None:
            output.append(replacement)
        else:
            output.append(token)

    return "".join(output)

# ============================================================
# PREPROCESS PIPELINE 
# ============================================================

def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")

    teencode = load_teencode_dictionary(DEFAULT_TEENCODE_PATH)

    text = normalize_unicode(text)
    text = lowercase(text)
    text = normalize_emoji_spacing(text)
    text = collapse_repeated_characters(text)
    text = expand_teencode(text, teencode)
    text = normalize_whitespace(text)

    return text

if __name__ == "__main__":

    examples = [
        "Em được làm fan cứng luôn rồi nè ❤️ reaction quá hay quá cute coi mấy giờ này quá hợp lí =]]]",
        "CÔN ĐỒ CỤC SÚC VÔ NHÂN TÍNH ĐỀ NGHỊ VN. NHÀ NƯỚC VN BAN THƯỞNG.",
        "M.n ơi cho mik hỏi cái này dc koooo ❤️❤️❤️",
        "Đúng là bọn mắt híp lò xo thụt :)))",
        "mik ko biet j het",
    ]

    for raw_text in examples:
        processed = preprocess_text(raw_text)

        print("=" * 80)
        print("RAW      :", raw_text)
        print("PROCESSED:", processed)