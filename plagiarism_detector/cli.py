"""Command-line interface for plagiarism detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .detector import analyze_document_set


def _read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect suspicious overlap between documents.")
    parser.add_argument("--query", required=True, help="Path to the suspicious submission.")
    parser.add_argument(
        "--sources",
        nargs="+",
        required=True,
        help="One or more reference documents to compare against.",
    )
    parser.add_argument("--window-size", type=int, default=2, help="Max sentence window size.")
    parser.add_argument("--min-score", type=float, default=0.48, help="Minimum match score.")
    parser.add_argument("--json", action="store_true", help="Return machine-readable JSON.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    query_text = _read_text(args.query)
    sources = {Path(path).name: _read_text(path) for path in args.sources}
    report = analyze_document_set(
        query_text,
        sources,
        window_size=args.window_size,
        min_score=args.min_score,
    )

    if args.json:
        payload = {
            "top_source": report.top_source,
            "source_scores": report.source_scores,
            "matches": [
                {
                    "source_name": match.source_name,
                    "score": round(match.score, 3),
                    "query_passage": match.query_passage,
                    "source_passage": match.source_passage,
                }
                for match in report.matches
            ],
        }
        print(json.dumps(payload, indent=2))
        return

    print("Plagiarism Detection Report")
    print("==========================")
    print(f"Top source: {report.top_source or 'No strong source found'}")
    print(f"Flagged passages: {len(report.matches)}")
    for source_name, score in report.source_scores.items():
        print(f"- {source_name}: average score {score:.3f}")
    if report.matches:
        print("\nTop passage matches")
        for match in report.matches[:5]:
            print(f"[{match.score:.3f}] {match.source_name}")
            print(f"  query : {match.query_passage}")
            print(f"  source: {match.source_passage}")


if __name__ == "__main__":
    main()

