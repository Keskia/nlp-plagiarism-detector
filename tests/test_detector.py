from __future__ import annotations

import unittest
from pathlib import Path

from plagiarism_detector.detector import analyze_document_set, score_passages


BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = BASE_DIR / "sample_data"


class DetectorTests(unittest.TestCase):
    def test_similar_passages_score_high(self) -> None:
        query = SAMPLE_DIR.joinpath("suspicious_submission.txt").read_text(encoding="utf-8")
        source = SAMPLE_DIR.joinpath("original_article.txt").read_text(encoding="utf-8")
        score = score_passages(query, source)
        self.assertGreater(score, 0.6)

    def test_document_set_ranks_original_article_first(self) -> None:
        query = SAMPLE_DIR.joinpath("suspicious_submission.txt").read_text(encoding="utf-8")
        sources = {
            "original_article.txt": SAMPLE_DIR.joinpath("original_article.txt").read_text(encoding="utf-8"),
            "background_notes.txt": SAMPLE_DIR.joinpath("background_notes.txt").read_text(encoding="utf-8"),
        }
        report = analyze_document_set(query, sources)
        self.assertEqual(report.top_source, "original_article.txt")
        self.assertGreaterEqual(len(report.matches), 2)


if __name__ == "__main__":
    unittest.main()

