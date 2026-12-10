"""A positive control for H1: a data file in which one author's text appears twice, as two players.

    python duplicate.py data.pt data_dup.pt --keep austen_a,dickens,trollope,shakespeare,whitman,twain,doyle --copy doyle

Theory fixes the answer: the two copies are interchangeable, so Shapley must give them equal credit, and
leave-one-out gives each copy only what the other cannot replace, which is near zero if one copy already
supplies the style (Ghorbani & Zou 2019, Sec. 1). The copy is named <author>_copy and placed last; its
held-out text is the original's, so its outputs are prompted from the same text.
"""
import argparse

import torch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--keep", required=True, help="comma-separated authors to keep, in order")
    p.add_argument("--copy", required=True, help="the author to duplicate (must be kept)")
    args = p.parse_args()
    data = torch.load(args.data)
    keep = args.keep.split(",")
    missing = [a for a in keep + [args.copy] if a not in data["authors"]]
    if missing or args.copy not in keep:
        raise SystemExit(f"unknown or unkept authors: {missing or args.copy}")
    copy = args.copy + "_copy"
    out = dict(data, authors=keep + [copy])
    for key in ("train", "held_out", "books"):
        out[key] = {a: data[key][a] for a in keep}
        out[key][copy] = data[key][args.copy]
    torch.save(out, args.out)
    print(f"{len(out['authors'])} players: {', '.join(out['authors'])}")


if __name__ == "__main__":
    main()
