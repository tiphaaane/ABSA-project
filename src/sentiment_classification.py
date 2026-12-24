import torch

from pathlib import Path
from functools import lru_cache
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT / "models" / "bert_sentiment_classifier"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ID_TO_SENTIMENT = {
    0: "positive",
    1: "negative",
    2: "neutral",
    3: "conflict"
}

MAX_LENGTH = 512 


@lru_cache(maxsize=1)
def load_sentiment_model():
    """Load the trained sentiment model and tokenizer."""

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH)
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH)
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


def classify_sentiments(
    text: str,
    aspects: list[str]
) -> list[dict]:

    """Predict sentiments for multiple aspects in a sentence."""

    if not aspects:
        return []

    tokenizer, model = load_sentiment_model()

    # Create one sentence-aspect pair per aspect
    encoding = tokenizer(
        [text] * len(aspects),
        aspects,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in encoding.items()
    }

    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )

    results = []

    for aspect, probs in zip(aspects, probabilities):

        predicted_id = probs.argmax().item()

        results.append({
            "aspect": aspect,
            "sentiment": ID_TO_SENTIMENT[predicted_id],
            "confidence": probs[predicted_id].item()
        })

    return results


def classify_sentiment(text: str, aspect: str) -> dict:
    """Predict the sentiment of a single aspect."""

    return classify_sentiments(text, [aspect])[0]


if __name__ == "__main__":

    sentence = (
        "The food was delicious but the service was terrible."
    )

    for prediction in classify_sentiments(
        sentence,
        ["food", "service"]
    ):
        print(prediction)