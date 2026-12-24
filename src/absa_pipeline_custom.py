
from .aspect_extraction import extract_aspect_spans
from .sentiment_classification_custom import classify_custom_sentiment


def analyze_review_custom(text: str) -> list[dict]:
    """Analyze a review using the existing ATE and custom ASC models."""

    if not isinstance(text, str) or not text.strip():
        return []

    # Step 1: Extract aspect terms
    aspects = extract_aspect_spans(text)

    if not aspects:
        return []

    # Step 2: Classify each aspect with the custom ASC model
    results = []

    for aspect in aspects:
        prediction = classify_custom_sentiment(
            text,
            aspect["aspect"]
        )

        results.append({
            "aspect": aspect["aspect"],
            "start": aspect["start"],
            "end": aspect["end"],
            "sentiment": prediction["sentiment"],
            "confidence": prediction["confidence"]
        })

    return results
