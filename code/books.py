"""Turn hand-downloaded Project Gutenberg books into per-author character data.

Download each book's "Plain Text UTF-8" file by hand (the site asks people not to script downloads)
and put it in a folder per author, named as the author should appear:

    books/
      austen/      pride-and-prejudice.txt  emma.txt  persuasion.txt  ...
      dickens/     ...
      base/        about 20 other books, used only for the base model

Then:
    python books.py books data.pt --split austen --order austen,dickens,trollope,shakespeare,whitman,twain,doyle

strips Gutenberg's header and licence, maps text to a fixed ~96-character alphabet, splits the named
author's books into two pseudo-authors (austen_a, austen_b), puts the --order authors first, holds out the last 10% of each author's text,
and saves everything as one file for coalitions.py.
"""
import re
import sys
import unicodedata
from pathlib import Path

import torch

# Newline plus printable ASCII; every book is mapped onto these characters.
ALPHABET = "\n" + "".join(chr(c) for c in range(32, 127))
INDEX = {ch: i for i, ch in enumerate(ALPHABET)}
REPLACE = {"‘": "'", "’": "'", "“": '"', "”": '"', "—": "--", "–": "-",
           "…": "...", " ": " ", "æ": "ae", "œ": "oe", "\t": "    "}
START = re.compile(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.MULTILINE | re.IGNORECASE)
END = re.compile(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.MULTILINE | re.IGNORECASE)


def strip_gutenberg(text):
    """Keep only the book: drop everything up to the START marker and from the END marker on."""
    start, end = START.search(text), END.search(text)
    if start:
        text = text[start.end():]
        end = END.search(text)
    if end:
        text = text[:end.start()]
    return text.strip() + "\n"


def normalise(text):
    """Map text onto ALPHABET: typographic quotes and dashes become ASCII, accents are dropped,
    single line breaks inside paragraphs become spaces, and anything else unknown is removed."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(REPLACE.get(ch, ch) for ch in text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if ch in INDEX)
    text = re.sub(r"(?<!\n)\n(?=[^\n])", " ", text)  # unwrap hard-wrapped lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return re.sub(r" {2,}", " ", text)


def encode(text):
    return torch.tensor([INDEX[ch] for ch in text], dtype=torch.uint8)


def decode(codes):
    return "".join(ALPHABET[int(c)] for c in codes)


def read_book(path):
    return normalise(strip_gutenberg(Path(path).read_text(encoding="utf-8-sig", errors="replace")))


def split_books(books, parts=2):
    """Divide one author's books into `parts` groups of nearly equal size, keeping each book whole
    (largest books first, each to the currently smallest group)."""
    groups = [[] for _ in range(parts)]
    for name, text in sorted(books.items(), key=lambda kv: -len(kv[1])):
        min(groups, key=lambda g: sum(len(t) for _, t in g)).append((name, text))
    return groups


def build(root, split=(), held_out=0.1, order=()):
    """Read root/<author>/*.txt and return {"authors": [...], "train": {...}, "held_out": {...},
    "base": tensor, "books": {author: [file names]}, "alphabet": ALPHABET}.
    Folders named in `order` come first, in that order (coalitions.py --authors 8 takes the first 8); the rest
    follow alphabetically."""
    authors, train, test, books_used = [], {}, {}, {}
    base = []
    rank = {name: i for i, name in enumerate(order)}
    folders = sorted((p for p in Path(root).iterdir() if p.is_dir()), key=lambda p: (rank.get(p.name, len(rank)), p.name))
    for folder in folders:
        books = {p.name: read_book(p) for p in sorted(folder.glob("*.txt"))}
        if not books:
            continue
        if folder.name == "base":
            base = list(books.values())
            continue
        groups = split_books(books) if folder.name in split else [list(books.items())]
        for g, group in enumerate(groups):
            name = folder.name + ("_" + "abcdefgh"[g] if len(groups) > 1 else "")
            text = "\n\n".join(t for _, t in group)
            cut = int(len(text) * (1 - held_out))
            authors.append(name)
            train[name], test[name] = encode(text[:cut]), encode(text[cut:])
            books_used[name] = [b for b, _ in group]
    if not base:
        raise ValueError(f"put the base model's books in {Path(root) / 'base'}")
    return {"authors": authors, "train": train, "held_out": test, "base": encode("\n\n".join(base)),
            "books": books_used, "alphabet": ALPHABET}


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit(__doc__)
    def listed(flag):  # the comma-separated names after a flag, e.g. --order austen,dickens
        return args[args.index(flag) + 1].split(",") if flag in args else []

    data = build(args[0], split=listed("--split"), order=listed("--order"))
    torch.save(data, args[1])
    print(f"{len(data['authors'])} authors; base model text {len(data['base']):,} characters")
    for name in data["authors"]:
        print(f"  {name:<12} {len(data['train'][name]):>10,} train  {len(data['held_out'][name]):>8,} held out"
              f"  {', '.join(data['books'][name])}")


if __name__ == "__main__":
    main()
