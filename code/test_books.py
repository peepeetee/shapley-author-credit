"""Checks books.py on small made-up files. Run: python test_books.py"""
import tempfile
from pathlib import Path

from books import ALPHABET, build, decode, encode, normalise, split_books, strip_gutenberg

GUTENBERG = """The Project Gutenberg eBook of Example
Licence text that should go.
*** START OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***
Chapter 1

“It is a truth,” she said—and
it was. Café æther.
*** END OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***
More licence text.
"""


def test_strip_and_normalise():
    text = normalise(strip_gutenberg(GUTENBERG))
    assert "Licence" not in text and "licence" not in text
    assert text == 'Chapter 1\n\n"It is a truth," she said--and it was. Cafe aether.\n'
    assert len(ALPHABET) == 96 and set(text) <= set(ALPHABET)
    assert decode(encode(text)) == text


def test_split_books_balances_whole_books():
    books = {"a": "x" * 50, "b": "x" * 40, "c": "x" * 30, "d": "x" * 20}
    groups = split_books(books)
    sizes = sorted(sum(len(t) for _, t in g) for g in groups)
    assert sizes == [70, 70] and sorted(n for g in groups for n, _ in g) == ["a", "b", "c", "d"]


def test_build():
    with tempfile.TemporaryDirectory() as root:
        for author, names in {"austen": ["p.txt", "e.txt"], "twain": ["h.txt"], "base": ["x.txt"]}.items():
            (Path(root) / author).mkdir()
            for name in names:
                (Path(root) / author / name).write_text(GUTENBERG.replace("Example", name) * 1, encoding="utf-8")
        data = build(root, split=["austen"])
    assert data["authors"] == ["austen_a", "austen_b", "twain"]
    assert sorted(data["books"]["austen_a"] + data["books"]["austen_b"]) == ["e.txt", "p.txt"]
    assert all(len(data["train"][a]) > 0 and len(data["held_out"][a]) > 0 for a in data["authors"])


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok", test.__name__)
    print(f"all {len(tests)} checks passed")
