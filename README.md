# NLP Plagiarism Detection

Detects suspicious overlap between a submitted text and a set of reference documents.

## What It Shows

- Passage-level plagiarism detection, not just whole-document similarity
- Hybrid scoring using lexical overlap, cosine similarity, and sequence matching
- Explainable output with ranked evidence
- Clean Python packaging and test coverage

## Demo

```bash
python -m plagiarism_detector.cli \
  --query sample_data/suspicious_submission.txt \
  --sources sample_data/original_article.txt sample_data/background_notes.txt
```

## Example Output

```text
Top source: original_article.txt
Average score: 0.84
Flagged passages: 4
```

## Project Structure

```text
plagiarism_detector/
  cli.py
  detector.py
  text.py
tests/
sample_data/
```

## Recruiter Angle

This project demonstrates practical NLP problem solving without hiding behind a heavy framework. It is easy to extend with embeddings, sentence transformers, or a document database.

