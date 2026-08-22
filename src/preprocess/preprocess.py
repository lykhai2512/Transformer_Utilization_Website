import json
import re
import unicodedata
from pathlib import Path
import pandas as pd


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

def preprocess_text(text: str, teencode_dictionary: dict[str, str]) -> str:
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")

    text = normalize_unicode(text)
    text = lowercase(text)
    text = normalize_emoji_spacing(text)
    text = collapse_repeated_characters(text)
    text = expand_teencode(text, teencode_dictionary)
    text = normalize_whitespace(text)

    return text

if __name__ == "__main__":
    input_path = Path("../../data/raw/test.csv")
    output_path = Path("../../data/cleaned/test.csv")

    # Load raw dataset
    df = pd.read_csv(input_path)

    if "free_text" not in df.columns:
        raise ValueError(
            f"Expected column 'free_text', "
            f"but got: {list(df.columns)}"
        )

    # Load fixed teen-code dictionary
    teencode_dictionary = load_teencode_dictionary()

    # Handle missing values before preprocessing
    df["free_text"] = df["free_text"].fillna("").astype(str)

    # Preprocess text
    df["free_text"] = df["free_text"].apply(
        lambda x: preprocess_text(
            x,
            teencode_dictionary=teencode_dictionary,
        )
    )

    # Remove rows with empty text after preprocessing
    before_drop = len(df)

    df["free_text"] = df["free_text"].str.strip()

    df = df[df["free_text"] != ""].copy()

    removed = before_drop - len(df)

    # Create output directory
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save cleaned dataset
    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"[DONE] Input   : {input_path}")
    print(f"[DONE] Output  : {output_path}")
    print(f"[DONE] Rows    : {len(df):,}")
    print(f"[REMOVED] Empty texts: {removed:,}")