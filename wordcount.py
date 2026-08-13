#!/usr/bin/env python3
"""Count words in a LaTeX passage against the Task 1 limits.

The spec caps Parts 1.2-1.6 at 50 words each, 1.7 at 400, and each of the two
Part 1.2 dataset items at 100. `wc -w` over-counts because it treats LaTeX
commands, citation keys and math as words, so a passage that passes wc can still
be over, and one that fails wc can be fine.

Usage
-----
    python3 wordcount.py 50 < section_1_2.tex
    pbpaste | python3 wordcount.py 50
    python3 wordcount.py 400 --file cover_letter.tex

Counting rules: control sequences are dropped, but the readable argument of
text-bearing macros (\\emph, \\textbf, \\textit, \\underline) is kept, since a
marker reads those words. Citations, refs, labels and comments are dropped.
"""

import argparse
import re
import sys

LIMITS = {
    "1.2": 50, "1.3": 50, "1.4": 50, "1.5": 50, "1.6": 50,
    "1.7": 400, "datasets": 100,
}

# Macros whose braced argument is readable prose and must stay in the count.
TEXT_MACROS = ("emph", "textbf", "textit", "texttt", "underline", "textsc")


def strip_latex(src: str) -> str:
    src = re.sub(r"(?<!\\)%.*", "", src)                      # comments
    src = re.sub(r"\$[^$]*\$", " ", src)                      # inline math
    src = re.sub(r"\\begin\{.*?\}|\\end\{.*?\}", " ", src)    # environments
    # Drop macros that carry no readable prose, argument included.
    src = re.sub(r"\\(?:cite[tp]?|ref|label|url|includegraphics|input|todo|update)"
                 r"\s*(?:\[[^\]]*\])?\s*\{[^}]*\}", " ", src)
    # Unwrap text-bearing macros, keeping their argument.
    for macro in TEXT_MACROS:
        src = re.sub(rf"\\{macro}\s*\{{([^}}]*)\}}", r"\1", src)
    src = re.sub(r"\\[a-zA-Z@]+\*?", " ", src)                # any remaining macro
    src = re.sub(r"[{}~&\\]", " ", src)                        # residual syntax
    return src


def count_words(src: str) -> list[str]:
    text = strip_latex(src)
    # A word must contain at least one letter or digit; bare punctuation is not a word.
    return [w for w in text.split() if re.search(r"[A-Za-z0-9]", w)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("limit", nargs="?", type=int,
                    help="word limit to check against (50, 100 or 400)")
    ap.add_argument("--file", help="read from this file instead of stdin")
    ap.add_argument("--show", action="store_true",
                    help="print the counted words, to debug a surprising count")
    args = ap.parse_args()

    src = open(args.file, encoding="utf-8").read() if args.file else sys.stdin.read()
    if not src.strip():
        print("nothing to count — stdin was empty", file=sys.stderr)
        return 2

    words = count_words(src)
    n = len(words)

    if args.show:
        print(" ".join(words), end="\n\n")

    if args.limit is None:
        print(f"{n} words")
        print("limits: " + ", ".join(f"{k}={v}" for k, v in LIMITS.items()))
        return 0

    slack = args.limit - n
    if slack >= 0:
        print(f"{n}/{args.limit} words — OK, {slack} to spare")
        return 0
    print(f"{n}/{args.limit} words — OVER by {-slack}. Cut {-slack} word(s).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
