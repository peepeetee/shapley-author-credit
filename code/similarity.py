"""Credit by resemblance (H4): character n-gram TF-IDF cosine similarity between each output and each
author's training text. It uses no model at all, like the edge detector in Adebayo et al. (2018)."""
import math

import torch

BUCKETS = 1 << 18  # n-grams are hashed into this many slots


def ngram_counts(codes, n=3):
    x = codes.long()
    if len(x) < n:
        return torch.zeros(BUCKETS)
    ids = torch.zeros(len(x) - n + 1, dtype=torch.long)
    for j in range(n):
        ids = ids * 97 + x[j:len(x) - n + 1 + j]
    return torch.bincount(ids % BUCKETS, minlength=BUCKETS).float()


def similarity_credit(author_texts, outputs, n=3):
    """Cosine similarity between each output and each author's text: (authors, outputs), negatives impossible.
    Each author's text is one document for the inverse document frequency."""
    counts = torch.stack([ngram_counts(t, n) for t in author_texts])
    df = (counts > 0).sum(0).float()
    idf = torch.log((1 + len(author_texts)) / (1 + df)) + 1  # smoothed, as in scikit-learn
    authors = torch.nn.functional.normalize(counts * idf, dim=1)
    credit = torch.zeros(len(author_texts), len(outputs), dtype=torch.float64)
    for o, output in enumerate(outputs):
        vector = ngram_counts(output, n) * idf
        norm = vector.norm()
        if norm > 0:
            credit[:, o] = (authors @ (vector / norm)).double()
    return credit


if __name__ == "__main__":
    from books import encode
    texts = [encode("the cat sat on the mat " * 50), encode("quick brown fox jumps " * 50)]
    credit = similarity_credit(texts, [encode("the cat sat"), encode("brown fox"), encode("zz")])
    assert credit[0, 0] > credit[1, 0] and credit[1, 1] > credit[0, 1] and credit[:, 2].abs().sum() == 0
    assert math.isclose(float(similarity_credit(texts, [texts[0]])[0, 0]), 1.0, rel_tol=1e-5)
    print("similarity checks passed")
