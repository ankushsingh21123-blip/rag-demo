"""Extract quotations from ranked support results without provider dependencies."""

# Retrieval similarity is a heuristic, not a calibrated confidence score.
MIN_SIMILARITY = 0.30
NO_MATCH = (
    "No sufficiently close passage was found. "
    "Try a question about the fictional help documents."
)


def quote_passages(rows):
    citations = [row for row in rows if float(row["score"]) >= MIN_SIMILARITY]
    answer = " ".join(
        f'[{i}] {row["content"]}' for i, row in enumerate(citations, 1)
    )
    return {"answer": answer or NO_MATCH, "citations": citations}
