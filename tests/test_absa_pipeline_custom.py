"""Unit tests for deployed ABSA integration and its context heuristic.

All model predictions are mocked. These tests require no model downloads and
do not establish model accuracy.
"""
import unittest
from unittest.mock import call, patch

from src.absa_pipeline_custom import analyze_review_custom
from src.sentiment_classification_custom import isolate_aspect_context


class TestCustomABSAPipeline(unittest.TestCase):
    @patch("src.absa_pipeline_custom.extract_aspect_spans")
    @patch("src.absa_pipeline_custom.classify_custom_sentiment")
    def test_invalid_or_empty_input_skips_models(self, classify, extract):
        for value in (None, 42, [], "", "   ", "\n\t"):
            with self.subTest(value=value):
                self.assertEqual(analyze_review_custom(value), [])
        extract.assert_not_called()
        classify.assert_not_called()

    @patch("src.absa_pipeline_custom.extract_aspect_spans")
    @patch("src.absa_pipeline_custom.classify_custom_sentiment")
    def test_no_aspects_skips_classification(self, classify, extract):
        extract.return_value = []
        text = "I really enjoyed it."
        self.assertEqual(analyze_review_custom(text), [])
        extract.assert_called_once_with(text)
        classify.assert_not_called()

    @patch("src.absa_pipeline_custom.extract_aspect_spans")
    @patch("src.absa_pipeline_custom.classify_custom_sentiment")
    def test_multiple_aspects_and_three_supported_labels(self, classify, extract):
        text = "The food was great but the service was bad. Prices are listed."
        aspects = ["food", "service", "Prices"]
        extract.return_value = [
            {"aspect": term, "start": text.index(term),
             "end": text.index(term) + len(term)}
            for term in aspects
        ]
        classify.side_effect = [
            {"aspect": "food", "sentiment": "positive", "confidence": 0.95},
            {"aspect": "service", "sentiment": "negative", "confidence": 0.92},
            {"aspect": "Prices", "sentiment": "neutral", "confidence": 0.80},
        ]
        results = analyze_review_custom(text)
        self.assertEqual(len(results), 3)
        self.assertEqual([x["sentiment"] for x in results],
                         ["positive", "negative", "neutral"])
        self.assertEqual([x["confidence"] for x in results], [0.95, 0.92, 0.80])
        for item, expected in zip(results, extract.return_value):
            self.assertEqual(set(item), {"aspect", "start", "end", "sentiment", "confidence"})
            self.assertEqual(item["start"], expected["start"])
            self.assertEqual(item["end"], expected["end"])
            self.assertEqual(text[item["start"]:item["end"]], item["aspect"])
            self.assertTrue(0 <= item["confidence"] <= 1)
        extract.assert_called_once_with(text)
        self.assertEqual(classify.call_args_list, [call(text, a) for a in aspects])

    @patch("src.absa_pipeline_custom.extract_aspect_spans")
    @patch("src.absa_pipeline_custom.classify_custom_sentiment")
    def test_repeated_aspects_keep_distinct_offsets(self, classify, extract):
        text = "Food was good. Food was cold."
        second = text.index("Food", 1)
        extract.return_value = [
            {"aspect": "Food", "start": 0, "end": 4},
            {"aspect": "Food", "start": second, "end": second + 4},
        ]
        classify.return_value = {"aspect": "Food", "sentiment": "positive", "confidence": 0.9}
        results = analyze_review_custom(text)
        self.assertEqual([r["start"] for r in results], [0, second])
        self.assertEqual(classify.call_count, 2)
        # Repeated occurrences are preserved; their sentiment may still be ambiguous
        # because the classifier currently receives only the aspect string.


class TestAspectContextIsolation(unittest.TestCase):
    def test_contrasting_opinions(self):
        text = "The screen is excellent but the battery is terrible."
        self.assertEqual(isolate_aspect_context(text, "screen"), "The screen is excellent")
        self.assertEqual(isolate_aspect_context(text, "battery"), "the battery is terrible.")

    def test_limited_coordinated_clause_rule(self):
        text = "The keyboard is comfortable and the touchpad is terrible."
        self.assertEqual(isolate_aspect_context(text, "touchpad"), "the touchpad is terrible.")

    def test_multiword_case_insensitive_target(self):
        text = "The battery life is excellent However the screen is dim."
        self.assertEqual(isolate_aspect_context(text, "BATTERY LIFE"), "The battery life is excellent")

    def test_original_context_if_no_matching_clause(self):
        text = "The screen is excellent but the battery is terrible."
        self.assertEqual(isolate_aspect_context(text, "keyboard"), text)

    def test_original_context_without_split(self):
        text = "The battery life is excellent."
        self.assertEqual(isolate_aspect_context(text, "battery life"), text)


if __name__ == "__main__":
    unittest.main()
