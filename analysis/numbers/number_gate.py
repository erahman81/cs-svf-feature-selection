"""Manuscript number gate (audit item 2, Nov 6, 2026). EVALUATION ONLY: reads files, runs nothing.

Every number printed in the manuscript is either
  TRACED    matched by a claim (claims.py) or a table rule (tables.py) to one tracked output file and
            row, or to one line of code for a design constant, and equal to it at the printed precision;
  EXEMPT    not a result: a section/table/figure reference, a citation year, a date, a list marker,
            an equation number, notation inside a formula or the algorithm box, or the reference list
            (the rule that exempted it is reported per number);
  or a failure:
  MISMATCH  traced, but the printed value differs from its source at the printed precision;
  NO_SOURCE traced to a source that is missing (file absent, row not found, more than one row);
  NO_FILE   a result stated in the text that no tracked file holds (listed, does not fail the gate; each
            needs a decision: add the file, or drop the number);
  UNTRACED  no claim, no table rule and no exemption covers it;
  STALE     (per claim) the claim's anchor text is no longer in the manuscript.

The gate passes only with zero MISMATCH, NO_SOURCE, UNTRACED and STALE. It is meant to be rerun after
any rerun that changes the stored outputs (synthetic seed fix, Powershap rerun):
  1. regenerate the outputs, in this order (each takes the repo root first):
       analysis/final_v2/final_analysis_v2.py      (analysis_final_v2 tables)
       analysis/section6/section6_numbers.py       (section6_*.csv and section6_values.csv)
       analysis/stability_fixedk/fixedk_stability.py (fixed-k stability, if its inputs changed)
       analysis/numbers/raw_counts.py              (raw_counts.csv: surrogate fits, early stopping)
       analysis/final_v2/effect_sizes.py           (effect_sizes.csv, asserts it matches the Wilcoxon table)
  2. python analysis/numbers/number_gate.py <repo root> <manuscript.md> analysis/numbers/out_<version>
  3. every MISMATCH is either a manuscript number to update or a claim whose source moved.

Writes <out>/number_gate.csv (one row per manuscript number) and <out>/number_gate.md (summary and
every non-passing row). Exit code 0 only when the gate passes.
"""
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from resolve import Resolver, parse_printed, agrees  # noqa: E402

# ------------------------------------------------------------------ tokenizer
NUM = re.compile(r"(?<![\w.₀-₉⁰-⁹/^_])"            # not inside an identifier, subscript or path
                 r"([+−\-±]?)"
                 r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d*\.\d+|\d+)"
                 r"(?![\w₀-₉¹²³⁰-⁹]|\.\d)")
SCI = re.compile(r"\d+(?:\.\d+)?×10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+|(?<![\w.])\d+(?:\.\d+)?e-?\d+\b|(?<![\w.])\d+(?:\.\d+){2,}(?!\w|\.\d)")


def tokens(text):
    """Yield (line_no, section, table, start, end, raw, line) for every number in the manuscript."""
    sec, table, in_code = "", "", False
    for ln, line in enumerate(text.split("\n"), 1):
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and line.startswith("#"):
            sec = line.lstrip("#").strip()
            table = ""
            yield from ((ln, sec, "", m.start(), m.end(), m.group(0), line, "heading") for m in NUM.finditer(line))
            continue
        mt = re.match(r"\*\*Table (\d+)", line)
        if mt:
            table = f"Table {mt.group(1)}"
        elif table and not line.startswith("|") and line.strip() and not line.startswith("(") and not line.startswith("**Table"):
            table = ""
        masked, found = list(line), []
        kind = "code" if in_code else ""
        for m in SCI.finditer(line):                                    # scientific notation: one token
            found.append((ln, sec, table, m.start(), m.end(), m.group(0), line, kind))
            for i in range(m.start(), m.end()):
                masked[i] = "x"
        for m in NUM.finditer("".join(masked)):
            found.append((ln, sec, table, m.start(), m.end(), line[m.start():m.end()], line, kind))
        yield from sorted(found, key=lambda t: t[3])


# ------------------------------------------------------------------ exemptions (non-result numbers)
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
EXEMPT_RX = [
    ("cross-reference", re.compile(r"(?:Sections?|Tables?|Figures?|Supplement|Algorithm|lines?|steps?|[Rr]ules?|Eq\.|Equation|Identity|requirements?)"
                                   r"\s+(?:S?\d+(?:\.\d+)?[a-z]?(?:\s*(?:,|and|to|–|-|or)\s*S?\d+(?:\.\d+)?[a-z]?)*|\(\d\))")),
    ("cross-reference", re.compile(r"\(\s*(?:Section|Table|Figure|Supplement)s?\s[^)]*\)")),
    ("cross-reference", re.compile(r"\bS\d\b|\b(?:Figure|Table) \d+\s*\([a-z]\)|of \(\d\)|in \(\d\)")),
    ("date", re.compile(MONTH + r"\s+\d{1,2}(?!\d)(?:\s*[–-]\s*\d{1,2}(?!\d))?(?:,\s*(?:Oct|Nov)?\s*\d{1,2}(?!\d))*(?:,\s*\d{4})?")),
    ("date", re.compile(r"\bDate \(\d{4}\)|frozen-\d{4}-\d{2}-\d{2}|\b20[2-3]\d\b(?=\))")),
    ("citation", re.compile(r"\[[^\]]*\d{4}[^\]]*\]")),
    ("citation", re.compile(r"(?:et al\.|& [A-Z][\w-]+|[A-Z][\w-]+ and [A-Z][\w-]+|Gorodkin|Breiman|Tibshirani|[A-Z][a-zé-]+-[A-Z][a-z]+)\s*\[?(?:19|20)\d{2}[a-z]?\]?")),
    ("equation number", re.compile(r"\.\s+\(\d\)\s*$|\s\(\d\)\s*$")),
    ("list marker", re.compile(r"^\s*\d+\.\s")),
]
FORMULA = re.compile(r"[Σφ⌊⌈ℝ½𝟙]|\{1, …|max\(\|S\||\bO\(T|\[0, 1\]|_\{|\^\{|\bn_\w|\bE_k|\bw_k|\bR_\{|\bf_\w|\bi\s*=\s*\d|1\s*/\s*\(?K|K\s*−\s*1|3−h|p0|n_s\s*\+"
                     # v13 (Nov 19): generator notation in 5.2 and S2
                     r"|N\(0, 1\)|δ·1\[|1 \+ δ|3K \+ 3|\bab [<≥] 0|\bk\s*−\s*1|δ\(2\(")


def exemption(tok, sec, table, kind, line, s, e):
    if kind == "heading":
        return "heading"
    if sec in ("References",) or sec.startswith("References"):
        return "reference list"
    for name, rx in EXEMPT_RX:
        for m in rx.finditer(line):
            if m.start() <= s and e <= m.end():
                return name
    if kind == "code":
        return "algorithm box (constants traced in Table 1)"
    if sec.startswith("S1.") and line.startswith("|") and s > line.rstrip().rstrip("|").rfind("|"):
        return "cross-reference"
    for m in MANUAL:
        if (sec.startswith(m[0]) and m[1] in line and line.index(m[1]) <= s and e <= line.index(m[1]) + len(m[1])
                and tok.lstrip("+−-") == m[2]):
            return m[3]
    # notation: a number that sits inside a math expression (operators or symbols next to it)
    win = line[max(0, s - 12): e + 12]
    if FORMULA.search(win) and not re.search(r"\d\.\d\d\d", line[s:e]):
        return "notation"
    return None


# Numbers that are not results and have no file to trace to: each with its reason, so they are visible.
MANUAL = [
    ("1. Introduction", "a class holding 1% of the samples enters with weight 0.01", "1", "worked example"),
    ("1. Introduction", "a class holding 1% of the samples enters with weight 0.01", "0.01", "worked example"),
    ("3.4", "a class with 1% of the data enters with weight 0.01", "1", "worked example"),
    ("3.4", "a class with 1% of the data enters with weight 0.01", "0.01", "worked example"),
    ("2.4", "comparing fixed subset sizes from 3 to 30 features", "3", "describes a cited paper"),
    ("2.4", "comparing fixed subset sizes from 3 to 30 features", "30", "describes a cited paper"),
    ("5.6", "the conventional threshold P(ROPE) > 0.95 [Benavoli", "0.95", "reporting convention (cited)"),
    ("Figure captions", "The ROPE and the .95 line are post hoc reporting conventions", ".95", "reporting convention (Section 5.6)"),
    ("Figure captions", "differences near the .95 convention visible", ".95", "reporting convention (Section 5.6)"),
    ("5.1", "confirms that rule 5, applied", "5", "cross-reference (cleaning rule number)"),
    ("5.1", "instance with `land` = 1 falls", "1", "feature value in a data description, not a result"),
    ("Tables", "(rank 1 is best)", "1", "definition of rank order"),
    ("Tables", "Bold: Holm p < .05;", ".05", "significance level (Section 5.5)"),
    ("Tables", "The .95 threshold used in the text is a reporting convention", ".95", "reporting convention (Section 5.6)"),
    ("6.1", "below the 0.95 convention of Section 5.6", "0.95", "reporting convention (Section 5.6)"),
    ("6.1", "With logistic regression it was .894 and .916, below 0.95", "0.95", "reporting convention (Section 5.6)"),
    ("7.3", "the 0.95 reporting convention", "0.95", "reporting convention (Section 5.6)"),
    ("S1.", "P(ROPE) > 0.95 adopted as the reporting convention", "0.95", "reporting convention (Section 5.6)"),
    ("5.1", "fewer than 10 training instances after the cap", "10", "threshold in a description (cleaning rule 1)"),
    ("S10.", "correlation r (+1: CS-SVF higher on every dataset", "1", "definition of the correlation's upper end"),
    ("4.7", "O(T L D²)", "2", "notation"),
    ("4.7", "(p + n_s + 1)K values", "1", "notation (bias column)"),
    ("4.7", "76 × (16,063 + 100 + 1) × 14", "1", "notation (bias column)"),
    # v13 (Nov 19)
    ("4.7", "where the + 1 is the bias column", "1", "notation (bias column)"),
    ("Tables", "they may not sum to 1 because of rounding", "1", "definition (probabilities sum to 1)"),
    ("7.2", "a feature with 5 hits", "5", "worked example (hit count)"),
    ("7.2", "one with 4 hits", "4", "worked example (hit count)"),
    ("7.2", "accepts a 4-hit feature", "4", "worked example (hit count)"),
    ("7.2", "a feature needs at least 5 hits", "5", "worked example (follows from the two scores before it)"),
    ("7.2", "6.1 × 10⁻⁵", "10", "notation (power of ten; mantissa traced)"),
    ("7.2", "9.9 × 10⁻⁴", "10", "notation (power of ten; mantissa traced)"),
]


# ------------------------------------------------------------------ main
def main(root, manuscript, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    text = Path(manuscript).read_text(encoding="utf-8")
    R = Resolver(root)
    import claims as CL          # noqa: E402
    import tables as TB          # noqa: E402
    R.py = CL.PY

    toks = list(tokens(text))
    lines = text.split("\n")
    line_sec, sec, in_code = [""], "", False
    for l in lines:
        if l.startswith("```"):
            in_code = not in_code
        if not in_code and l.startswith("#"):
            sec = l.lstrip("#").strip()
        line_sec.append(sec)
    # index tokens by (line, start)
    by_pos = {(t[0], t[3]): t for t in toks}
    assigned = {}                # (line, start) -> dict(status, source, expected, note, claim)
    claim_rows = []

    # ---- prose claims
    for c in CL.CLAIMS:
        hits = [i for i, l in enumerate(lines, 1) if c.anchor in l and (not c.where or line_sec[i].startswith(c.where))]
        if not hits:
            claim_rows.append(dict(claim=c.id, status="STALE", anchor=c.anchor, printed=c.printed, source=c.source))
            continue
        for ln in hits[:1] if not c.all_lines else hits:
            line = lines[ln - 1]
            a0 = line.index(c.anchor)
            cand = [t for t in toks if t[0] == ln and a0 <= t[3] and t[4] <= a0 + len(c.anchor)
                    and t[5].lstrip("+−-±") == c.printed.lstrip("+−-±")]
            if len(cand) < c.occ:
                claim_rows.append(dict(claim=c.id, status="STALE", anchor=c.anchor, printed=c.printed, source=c.source,
                                       note=f"printed value not found in anchor on line {ln}"))
                continue
            t = cand[c.occ - 1]
            val, src, err = (None, None, None) if c.source == "lit" else R.get(c.source)
            if c.source == "lit":
                st, exp = "NO_FILE", "stated in the text, no tracked file holds it"
            elif err:
                st, exp = "NO_SOURCE", err
            else:
                ok, exp = agrees(t[5], val, c)
                st = "TRACED" if ok else "MISMATCH"
            assigned[(t[0], t[3])] = dict(status=st, source=src or c.source, expected=exp, note=c.note, claim=c.id)
            claim_rows.append(dict(claim=c.id, status=st, anchor=c.anchor, printed=t[5], source=src or c.source,
                                   expected=exp, line=ln))

    # ---- tables
    for res in TB.check_tables(text, toks, R):
        key = (res["line"], res["start"])
        assigned[key] = res

    # ---- every token
    rows = []
    for t in toks:
        ln, sec, table, s, e, raw, line, kind = t
        a = assigned.get((ln, s))
        if a:
            st = a["status"]; src = a.get("source", ""); exp = a.get("expected", ""); note = a.get("note", "")
            claim = a.get("claim", "")
        else:
            why = exemption(raw, sec, table, kind, line, s, e)
            st, src, exp, note, claim = ("EXEMPT", "", "", why, "") if why else ("UNTRACED", "", "", "", "")
        ctx = line[max(0, s - 50): e + 50].replace("|", "¦")
        rows.append(dict(line=ln, section=sec, table=table, printed=raw, status=st, source=src, expected=exp,
                         claim=claim, note=note, context=ctx))
    G = pd.DataFrame(rows)
    C = pd.DataFrame(claim_rows)
    G.to_csv(out / "number_gate.csv", index=False)
    C.to_csv(out / "number_gate_claims.csv", index=False)

    bad = G[G.status.isin(["MISMATCH", "NO_SOURCE", "UNTRACED"])]
    stale = C[C.status == "STALE"] if len(C) else C
    counts = G.status.value_counts().to_dict()
    L = ["# Manuscript number gate", "",
         f"*Manuscript: `{Path(manuscript).name}`. Generated by `analysis/numbers/number_gate.py`. Every number in the "
         "manuscript is listed in `number_gate.csv` with its status, source file and row, and the value expected at the "
         "printed precision.*", "",
         "| Status | Numbers |", "|---|---|"]
    for k in ("TRACED", "EXEMPT", "NO_FILE", "MISMATCH", "NO_SOURCE", "UNTRACED"):
        L.append(f"| {k} | {counts.get(k, 0)} |")
    L += [f"| STALE claims | {len(stale)} |", "",
          f"**Gate: {'PASS' if bad.empty and stale.empty else 'FAIL'}**", ""]
    traced = G[G.status == "TRACED"]
    L += ["## Traced numbers by source file", "", "| Source file | Numbers |", "|---|---|"]
    for f, n in traced.source.str.extract(r"([\w./-]+\.(?:csv|md|py|txt|json))")[0].fillna("other").value_counts().items():
        L.append(f"| `{f}` | {n} |")
    L.append("")
    ex = G[G.status == "EXEMPT"].note.value_counts()
    L += ["## Exempt numbers by rule", "", "| Rule | Numbers |", "|---|---|"] + [f"| {k} | {v} |" for k, v in ex.items()] + [""]
    for k in ("MISMATCH", "NO_SOURCE", "UNTRACED", "NO_FILE"):
        sub = G[G.status == k]
        if len(sub):
            L += [f"## {k} ({len(sub)})", "", "| Line | Section | Printed | Expected | Source | Context |", "|---|---|---|---|---|---|"]
            L += [f"| {r.line} | {r.section[:30]} | {r.printed} | {r.expected} | `{r.source}` | {r.context} |" for r in sub.itertuples()]
            L.append("")
    if len(stale):
        L += [f"## STALE claims ({len(stale)})", "", "| Claim | Anchor | Note |", "|---|---|---|"]
        L += [f"| {r.claim} | {r.anchor} | {getattr(r, 'note', '')} |" for r in stale.itertuples()]
    (out / "number_gate.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"gate {'PASS' if bad.empty and stale.empty else 'FAIL'}: " + ", ".join(f"{k} {v}" for k, v in counts.items())
          + f", STALE {len(stale)}")
    return 0 if bad.empty and stale.empty else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
