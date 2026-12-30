"""How much do the scores depend on label words sitting in the title?

Trains the TF-IDF baseline on original and masked titles and prints both.
Does not touch artifacts/eval/results.json.

Run:  python -m tessera_ml.masked_baseline
"""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .config import HEAD_ORDER
from .data import load_items
from .evaluate import classification_metrics

# words that give a label away but are not spelled like the label
EXTRA = """man woman mens womens boy girl kid kids unisex tee tees t-shirt tshirt shirt
sneaker sandal flipflop flip flop heel flat shoe bag watch sunglass brief trunk
navy grey gray sport formal casual ethnic party travel summer winter fall spring""".split()


def _stem(word: str) -> str:
    if word.endswith(("sses", "ches", "shes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def build_pattern(labels: dict[str, list[str]]) -> re.Pattern:
    words = set(EXTRA)
    for values in labels.values():
        for value in values:
            words.update(re.findall(r"[a-z]+", str(value).lower()))
    stems = sorted({_stem(w) for w in words if len(w) > 2}, key=len, reverse=True)
    body = "|".join(map(re.escape, stems))
    return re.compile(rf"\b(?:{body})(?:es|s)?(?:'s)?\b", re.IGNORECASE)


def mask(title: str, pattern: re.Pattern) -> str:
    return " ".join(pattern.sub(" ", title).split())


def main() -> None:
    df, labels = load_items()
    pattern = build_pattern(labels)
    masked = df["title"].map(lambda t: mask(str(t), pattern))

    print("Sample (check that no label words survive):")
    for i in df.sample(15, random_state=0).index:
        print(f"  {df.at[i, 'title']!r} -> {masked[i]!r}")

    is_train = (df["split"] == "train").to_numpy()
    is_test = (df["split"] == "test").to_numpy()
    scores = {}
    for name, titles in (("original", df["title"]), ("masked", masked)):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        xtr = vec.fit_transform(titles[is_train])
        xte = vec.transform(titles[is_test])
        scores[name] = {}
        for head in HEAD_ORDER:
            clf = LogisticRegression(max_iter=1000, C=5.0).fit(xtr, df[head][is_train])
            scores[name][head] = classification_metrics(df[head][is_test], clf.predict(xte))["macro_f1"]

    print(f"\n{'target':10s} original  masked   drop")
    for head in HEAD_ORDER:
        a, b = scores["original"][head], scores["masked"][head]
        print(f"{head:10s} {a:8.3f} {b:7.3f} {a - b:6.3f}")


if __name__ == "__main__":
    main()
