"""Carry number updates from apply_gate.py into claims.py (Nov 17, 2026; runbook D-046).

After apply_gate.py rewrites flagged numbers, every claim whose anchor contained one of them goes STALE. For each
L(...) entry this finds its anchor on the old manuscript line, applies the same token edits inside the anchor,
and rewrites the anchor and any printed value of that entry that was one of the edited tokens. Sources are
never touched. Entries whose anchor is not found, or found on several lines, are left alone and listed.

Usage: python analysis/numbers/update_claim_anchors.py <old manuscript> <changes csv from apply_gate> <claims.py>
"""
import ast
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import number_gate as ng  # noqa: E402


def main(old_ms, changes, claims_py):
    text = Path(old_ms).read_text(encoding="utf-8")
    lines = text.split("\n")
    ch = pd.read_csv(changes)
    T = list(ng.tokens(text))
    # edits per line: (start, end, old, new) aligned with the tokenizer
    want = {(r.line, str(r.printed)): [] for r in ch.itertuples()}
    for r in ch.itertuples():
        want[(r.line, str(r.printed))].append(str(r.new))
    edits = {}
    used = {}
    for t in T:
        k = (t[0], str(t[5]))
        if k in want:
            i = used.get(k, 0)
            # apply_gate changed only flagged tokens; the changes csv lists them in token order per line
            if i < len(want[k]):
                edits.setdefault(t[0], []).append((t[3], t[4], str(t[5]), want[k][i]))
            used[k] = i + 1
    src = Path(claims_py).read_text(encoding="utf-8")
    tree = ast.parse(src)
    bsrc = src.encode("utf-8")        # ast col offsets are UTF-8 byte offsets
    offs = [0]
    for ln in bsrc.split(b"\n"):
        offs.append(offs[-1] + len(ln) + 1)
    pos = lambda n, e=False: offs[(n.end_lineno if e else n.lineno) - 1] + (n.end_col_offset if e else n.col_offset)
    repl, skipped, done = [], [], 0
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "L" and len(node.args) >= 2):
            continue
        a = node.args[1]
        if not (isinstance(a, ast.Constant) and isinstance(a.value, str)):
            continue
        anchor = a.value
        hits = [i for i, L in enumerate(lines, 1) if anchor in L]
        hits = [h for h in hits if h in edits] if len(hits) > 1 else hits
        hits = hits[:1] if len(hits) > 1 and len({lines[h - 1] for h in hits}) >= 1 else hits   # same anchor, same edits
        if len(hits) != 1 or hits[0] not in edits:
            if hits and any(h in edits for h in hits):
                skipped.append(anchor[:70])
            continue
        ln = hits[0]
        s0 = lines[ln - 1].index(anchor)
        inside = [e for e in edits[ln] if s0 <= e[0] and e[1] <= s0 + len(anchor)]
        if not inside:
            continue
        new_anchor = anchor
        for s, e, old, new in sorted(inside, reverse=True):
            new_anchor = new_anchor[:s - s0] + new + new_anchor[e - s0:]
        repl.append((pos(a), pos(a, True), repr(new_anchor).replace("\\'", "'") if '"' in new_anchor else '"' + new_anchor + '"'))
        # printed values: k-th occurrence order in the anchor
        olds = [(old, new) for s, e, old, new in sorted(inside)]
        for it in node.args[2:]:
            if isinstance(it, ast.Tuple) and it.elts and isinstance(it.elts[0], ast.Constant):
                p = it.elts[0].value
                for j, (old, new) in enumerate(olds):
                    if old == p:
                        repl.append((pos(it.elts[0]), pos(it.elts[0], True), '"' + new + '"'))
                        olds.pop(j)
                        break
        done += 1
    for s, e, r in sorted(set(repl), reverse=True):
        bsrc = bsrc[:s] + r.encode("utf-8") + bsrc[e:]
    Path(claims_py).write_bytes(bsrc)
    print(f"{done} claim entries updated; ambiguous anchors left alone: {len(skipped)}")
    for s in skipped:
        print("  ", s)


if __name__ == "__main__":
    main(*sys.argv[1:4])
