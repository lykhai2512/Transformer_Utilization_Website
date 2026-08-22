from transformers import AutoTokenizer

DEFAULT_MODEL_NAME = "vinai/phobert-base"

# Load pretrained PhoBERT tokenizer
def load_tokenizer(model_name: str = DEFAULT_MODEL_NAME):

    return AutoTokenizer.from_pretrained(
        model_name
    )