import json

from .aspect_extraction import extract_aspect_spans
from .sentiment_classification import classify_sentiments


def analyze_review(text: str) -> list[dict]:

    """Automatically extract aspects and classify sentiments."""

    if not isinstance(text, str) or not text.strip():
        return []

    # Step 1: Aspect term extraction
    aspects = extract_aspect_spans(text)

    if not aspects:
        return []

    # Step 2: Aspect sentiment classification
    sentiments = classify_sentiments(
        text,
        [item["aspect"] for item in aspects]
    )

    # Step 3: Combine both model outputs
    results = []

    for aspect, sentiment in zip(aspects, sentiments):

        results.append({
            "aspect": aspect["aspect"],
            "start": aspect["start"],
            "end": aspect["end"],
            "sentiment": sentiment["sentiment"],
            "confidence": round(
                sentiment["confidence"], 4
            )
        })

    return results


if __name__ == "__main__":

    examples = [
        "The food was excellent but the service was terrible.",
        "The battery life is amazing but the keyboard is uncomfortable.",
        "The screen is beautiful and the speakers are disappointing.",
        "The prices are reasonable and the staff is friendly.",
        "I really enjoyed my experience."
    ]

    for sentence in examples:

        print("\nREVIEW:", sentence)

        predictions = analyze_review(sentence)

        print(json.dumps(predictions, indent=4))

        print("-" * 60)