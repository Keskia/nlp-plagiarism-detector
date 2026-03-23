"""Plagiarism detection package."""

from .detector import DetectionReport, PassageMatch, analyze_document_set

__all__ = ["DetectionReport", "PassageMatch", "analyze_document_set"]

