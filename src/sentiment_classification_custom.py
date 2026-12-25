
import re
import torch

from functools import lru_cache
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification


# Hugging Face model repository
MODEL_ID = "CamMetz/absa-asc-bert"

# Use GPU if available, otherwise CPU
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_LENGTH = 160


@lru_cache(maxsize=1)
def load_custom_sentiment_model():
    """Load the custom ASC model and tokenizer."""

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        token=False
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        token=False
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


def isolate_aspect_context(text, aspect):
    # First, split on contrastive conjunctions.
    segments = re.split(
        r"\b(?:but|however|whereas|although|while)\b",
        text,
        flags=re.IGNORECASE
    )

    # If there are multiple contrastive segments, select the relevant one.
    if len(segments) > 1:
        for segment in segments:
            if re.search(
                rf"\b{re.escape(aspect)}\b",
                segment,
                flags=re.IGNORECASE
            ):
                return segment.strip()

    # Otherwise, try splitting coordinated clauses with "and".
    and_segments = re.split(
        r"\band\b(?=\s+the\s+\w+\s+(?:is|are)\b)",
        text,
        flags=re.IGNORECASE
    )

    if len(and_segments) > 1:
        for segment in and_segments:
            if re.search(
                rf"\b{re.escape(aspect)}\b",
                segment,
                flags=re.IGNORECASE
            ):
                return segment.strip()

    # Keep the original text if no suitable split is found.
    return text

def classify_custom_sentiment(
    text: str,
    aspect: str
) -> dict:
    """Predict sentiment for one aspect using the custom ASC model."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text must not be empty.")

    if not isinstance(aspect, str) or not aspect.strip():
        raise ValueError("Aspect must not be empty.")

    tokenizer, model = load_custom_sentiment_model()

    # Isolate the context related to the target aspect
    context = isolate_aspect_context(text, aspect)

    # Mark the target aspect in the sentence
    marked_sentence = re.sub(
        re.escape(aspect),
        lambda match: f"[ASP] {match.group(0)} [/ASP]",
        context,
        count=1,
        flags=re.IGNORECASE
    )

    # Build the model input
    model_input = f"Aspect: {aspect}. Sentence: {marked_sentence}"

    encoding = tokenizer(
        model_input,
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
        )[0]

    predicted_id = probabilities.argmax().item()

    # Retrieve the sentiment label from the model configuration
    id_to_label = {
        int(key): value.lower()
        for key, value in model.config.id2label.items()
    }

    return {
        "aspect": aspect,
        "sentiment": id_to_label[predicted_id],
        "confidence": round(
            probabilities[predicted_id].item(), 4
        )
    }
