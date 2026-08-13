#!/usr/bin/env python3
"""Pre-submission checker for COSC2669 Individual Task 1, Part 1.

Checks the things that carry a 0-mark condition or a known presentation penalty,
so a script catches them rather than a marker. Run it on the .tex you are about to
compile, and on the compiled PDF, before you upload.

    python3 presubmit_check.py --tex /path/to/00_main.tex --pdf /path/to/report.pdf

Exit status is 1 if any BLOCKER is present, so it can gate a submit step.
Requires pdftotext for the PDF checks (skipped cleanly if unavailable).
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

BLOCKER, WARN, OK = "BLOCKER", "WARN", "OK"
results: list[tuple[str, str, str]] = []


def check(level: str, name: str, detail: str) -> None:
    results.append((level, name, detail))


# --- word caps declared by the spec, keyed by the template's subsection titles ---
CAPS = {
    "Industry Context": 50,
    "Role Focus": 50,
    "Value Creation": 50,
    "Values and Culture Alignment": 50,
    "Diversity and Inclusion": 50,
    "Cover Letter": 400,
}

PLACEHOLDERS = [
    "PASTE_CANONICAL_URL", "ADD_YOUR_GITHUB_REPO_URL", "REPLACE-WITH",
    "JOHN SMITH", "S12345678", "s12345678", "[[Remove before submitting",
    "REPLACE WITH", "<your", "example.com", "TBC", "XXX",
]

TUTORIAL_SECTIONS = [
    "Little LaTeX Tutorial", "Bibliography References", "A Little LaTeX",
]


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.split("\n"))


def expand_inputs(path: Path, seen: set[Path] | None = None, depth: int = 0) -> str:
    """Inline \\input and \\include so checks see the whole document.

    Without this the checker reports false blockers: the attribution statement
    lives in its own file, so scanning only the main .tex finds no 'AIA' line and
    wrongly claims it is missing.
    """
    seen = seen if seen is not None else set()
    path = path.resolve()
    if path in seen or depth > 8:
        return ""
    seen.add(path)
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return ""

    # Strip comments BEFORE looking for \input. The template disables its tutorial
    # section with "%\input{99-latex_tutorial}", and expanding that commented line
    # pulled the tutorial's own figure into the checks, which then reported a
    # figure missing \Description that is not in the document at all.
    text = strip_comments(text)

    def sub(m: re.Match) -> str:
        name = m.group(1).strip()
        for cand in (path.parent / name, path.parent / f"{name}.tex"):
            if cand.is_file():
                return "\n" + expand_inputs(cand, seen, depth + 1) + "\n"
        return m.group(0)

    return re.sub(r"\\(?:input|include)\{([^}]+)\}", sub, text)


def words_in(body: str) -> int:
    """Approximate the marker's count: drop commands, keep their readable arguments."""
    t = strip_comments(body)
    t = re.sub(r"\\(cite|ref|label|url|todo|update|wordcount)\s*\{[^}]*\}", " ", t)
    t = re.sub(r"\$[^$]*\$", " x ", t)
    t = re.sub(r"\\begin\{[^}]*\}|\\end\{[^}]*\}", " ", t)
    t = re.sub(r"\\[a-zA-Z@]+\*?", " ", t)          # commands, keep braces content
    t = re.sub(r"[{}\[\]~]", " ", t)
    return len([w for w in t.split() if any(c.isalnum() for c in w)])


def check_tex(path: Path) -> None:
    raw = expand_inputs(path)
    live = strip_comments(raw)

    # --- unwritten content ---
    # Count the command, not a brace-balanced argument: \todo{...} bodies often
    # contain nested braces (\ref{}, \texttt{}), and a naive [^{}]* pattern skips
    # exactly those, undercounting the markers that are still outstanding.
    todos = len(re.findall(r"\\todo\s*\{", live))
    check(BLOCKER if todos else OK, "No \\todo markers left",
          f"{todos} remaining — each renders in red in the PDF" if todos
          else "none remaining")

    updates = len(re.findall(r"\\update\{", live))
    check(BLOCKER if updates else OK, "No \\update markers left",
          f"{updates} remaining" if updates else "none remaining")

    # --- tutorial sections that trigger the 0-mark presentation condition ---
    found = [s for s in TUTORIAL_SECTIONS if s in live]
    check(BLOCKER if found else OK, "Template tutorial sections deleted",
          f"still present: {', '.join(found)}" if found else "not present")

    # --- placeholders ---
    hits = sorted({p for p in PLACEHOLDERS if p in live})
    check(BLOCKER if hits else OK, "No placeholder text",
          f"found: {', '.join(hits)}" if hits else "none found")

    # --- Overleaf link must be shareable ---
    if "overleaf.com/project/" in live:
        check(BLOCKER, "Overleaf link is shareable",
              "found a /project/ edit URL — a marker cannot open it; use the /read/ share link")
    elif "overleaf.com/read/" in live:
        check(OK, "Overleaf link is shareable", "/read/ link present")
    else:
        check(WARN, "Overleaf link is shareable", "no Overleaf URL found in this file")

    # --- attribution statement (named in the Presentation band) ---
    check(OK if "AIA" in live else BLOCKER, "AI Attribution Toolkit statement present",
          "found" if "AIA" in live else "no 'AIA ...' statement found")

    # --- declaration cross-reference sentence ---
    check(OK if "Condition 3" in live else WARN, "Declaration certification sentence",
          "present" if "Condition 3" in live else "not found — the template supplies it")

    # --- every figure needs \Description (acmart warns otherwise) ---
    figs = re.findall(r"\\begin\{figure\}(.*?)\\end\{figure\}", live, re.S)
    missing = sum(1 for f in figs if "\\Description" not in f)
    check(WARN if missing else OK, "Every figure has \\Description",
          f"{missing} of {len(figs)} figures missing one" if missing
          else f"all {len(figs)} figures have one")

    # --- word caps ---
    for title, cap in CAPS.items():
        m = re.search(r"\\subsection\{" + re.escape(title) + r"\}(.*?)(?=\\subsection|\\section|\Z)",
                      live, re.S)
        if not m:
            check(WARN, f"Word cap · {title}", "subsection not found")
            continue
        body = m.group(1)
        if "\\todo{" in body:
            check(WARN, f"Word cap · {title}", "still unwritten, cannot count")
            continue
        n = words_in(body)
        over = n - cap
        check(BLOCKER if over > 0 else OK, f"Word cap · {title}",
              f"{n}/{cap} words — OVER by {over}" if over > 0 else f"{n}/{cap} words")


def check_pdf(path: Path) -> None:
    if not shutil.which("pdftotext"):
        check(WARN, "PDF checks", "pdftotext not found — skipped")
        return
    txt = subprocess.run(["pdftotext", "-layout", str(path), "-"],
                         capture_output=True, text=True).stdout
    pages = txt.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]

    # body length: everything up to the page-limit divider
    div = next((i for i, p in enumerate(pages, 1) if "does not count" in p), None)
    if div is None:
        check(WARN, "Body within 3 pages",
              f"page-limit divider not found; PDF is {len(pages)} pages total")
    else:
        body = div
        check(BLOCKER if body > 3 else OK, "Body within 3 pages",
              f"body runs to page {body} of {len(pages)}" +
              (" — over the 3-page limit" if body > 3 else ""))

    for bad, label in [("[[TODO", "no [[TODO]] markers in the PDF"),
                       ("Remove before submitting", "no instruction blocks in the PDF"),
                       ("[?]", "no unresolved citations ([?])")]:
        present = bad in txt
        check(BLOCKER if present else OK, label,
              "found in the rendered PDF" if present else "clean")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", type=Path, help="the main .tex you are about to compile")
    ap.add_argument("--pdf", type=Path, help="the compiled PDF you are about to upload")
    a = ap.parse_args()
    if not a.tex and not a.pdf:
        ap.error("give --tex and/or --pdf")

    if a.tex:
        if not a.tex.exists():
            print(f"no such file: {a.tex}", file=sys.stderr)
            return 2
        check_tex(a.tex)
    if a.pdf:
        if not a.pdf.exists():
            print(f"no such file: {a.pdf}", file=sys.stderr)
            return 2
        check_pdf(a.pdf)

    width = max(len(n) for _, n, _ in results)
    blockers = 0
    print()
    for level, name, detail in results:
        mark = {OK: "  ok  ", WARN: " warn ", BLOCKER: "BLOCKER"}[level]
        print(f"[{mark}] {name:<{width}}  {detail}")
        blockers += level == BLOCKER
    print()
    if blockers:
        print(f"{blockers} blocker(s). Do not submit until these are clear.")
    else:
        print("No blockers. Check the warnings, then submit.")
    print("Reminder: the Condition 3 declaration is a SECOND PDF and is mandatory.")
    return 1 if blockers else 0


if __name__ == "__main__":
    sys.exit(main())
