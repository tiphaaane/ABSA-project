import unittest
from unittest.mock import patch

from src.absa_pipeline import analyze_review


class TestABSAPipeline(unittest.TestCase):

    def test_empty_review(self):
        self.assertEqual(analyze_review(""), [])

    def test_whitespace_review(self):
        self.assertEqual(analyze_review("   "), [])

    def test_invalid_input(self):
        self.assertEqual(analyze_review(None), [])

    @patch("src.absa_pipeline.extract_aspect_spans")
    @patch("src.absa_pipeline.classify_sentiments")
    def test_no_aspects(self, mock_asc, mock_ate):

        mock_ate.return_value = []

        result = analyze_review("I enjoyed it.")

        self.assertEqual(result, [])
        mock_asc.assert_not_called()

    @patch("src.absa_pipeline.extract_aspect_spans")
    @patch("src.absa_pipeline.classify_sentiments")
    def test_complete_pipeline(self, mock_asc, mock_ate):

        mock_ate.return_value = [
            {"aspect": "food", "start": 4, "end": 8},
            {"aspect": "service", "start": 27, "end": 34}
        ]

        mock_asc.return_value = [
            {
                "aspect": "food",
                "sentiment": "positive",
                "confidence": 0.95
            },
            {
                "aspect": "service",
                "sentiment": "negative",
                "confidence": 0.92
            }
        ]

        text = "The food was great but the service was bad."

        results = analyze_review(text)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["sentiment"], "positive")
        self.assertEqual(results[1]["sentiment"], "negative")

        for result in results:
            self.assertEqual(
                text[result["start"]:result["end"]],
                result["aspect"]
            )

        mock_asc.assert_called_once_with(
            text, ["food", "service"]
        )


if __name__ == "__main__":
    unittest.main()
