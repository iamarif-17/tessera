"""Classical baseline: TF-IDF on the title + logistic regression, one model per target."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .config import HEAD_ORDER
from .data import load_items
from .evaluate import classification_metrics, update_results


def main() -> None:
    df, _ = load_items()
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    xtr, xte = vec.fit_transform(tr["title"]), vec.transform(te["title"])
    per_target = {}
    for head in HEAD_ORDER:
        clf = LogisticRegression(max_iter=1000, C=5.0).fit(xtr, tr[head])
        per_target[head] = classification_metrics(te[head], clf.predict(xte))
        print(f"{head:9s} {per_target[head]}")
    update_results("text_tfidf", per_target)


if __name__ == "__main__":
    main()
