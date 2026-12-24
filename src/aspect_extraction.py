import re
import torch

from pathlib import Path
from functools import lru_cache
from transformers import AutoTokenizer
from transformers import AutoModelForTokenClassification


# Locate the saved ATE model
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "bert_aspect_extractor"

# Use GPU if available, otherwise CPU
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Label mapping used during training
ID_TO_LABEL = {
    0: "O",
    1: "B-ASP",
    2: "I-ASP"
}


@lru_cache(maxsize=1)
def load_model():
    """Load the tokenizer and trained ATE model once."""

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        use_fast=True
    )

    model = AutoModelForTokenClassification.from_pretrained(
        str(MODEL_PATH)
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


def extract_aspects(text: str) -> list[str]:
    """Extract aspect terms from an input sentence."""

    tokenizer, model = load_model()

    # Use the same word tokenization as during training
    matches = list(re.finditer(r"\w+|[^\w\s]", text))
    words = [match.group() for match in matches]

    if not words:
        return []

    # Convert words into BERT tokens
    encoding = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    word_ids = encoding.word_ids()

    # Avoid silently ignoring long inputs
    covered = {i for i in word_ids if i is not None}

    if len(covered) != len(words):
        raise ValueError("Input is too long. Split it into sentences.")

    inputs = {
        key: value.to(DEVICE)
        for key, value in encoding.items()
    }

    # Generate predictions
    with torch.inference_mode():
        outputs = model(**inputs)

    predictions = outputs.logits.argmax(dim=-1)[0].tolist()

    # Keep only the first BERT token of each word
    word_labels = ["O"] * len(words)
    previous_word = None

    for word_id, prediction in zip(word_ids, predictions):

        if word_id is not None and word_id != previous_word:
            word_labels[word_id] = ID_TO_LABEL[prediction]

        previous_word = word_id

    # Convert BIO labels into complete aspect terms
    aspects = []
    start = None

    for i, label in enumerate(word_labels + ["O"]):

        if start is not None and label != "I-ASP":
            aspects.append(
                text[matches[start].start():matches[i - 1].end()]
            )
            start = None

        if label == "B-ASP":
            start = i

        elif label == "I-ASP" and start is None:
            start = i

    return aspects


# Test the model when running this file directly
if __name__ == "__main__":

    examples = [
        "The food was delicious but the service was terrible.",
        "The battery life is excellent but the keyboard is uncomfortable.",
        "The atmosphere was lovely and the prices were reasonable.",
        "The screen is beautiful but the speakers are disappointing.",
        "I really enjoyed my experience."
    ]

    for sentence in examples:
        print("Sentence:", sentence)
        print("Aspects:", extract_aspects(sentence))
        print("-" * 60)
        