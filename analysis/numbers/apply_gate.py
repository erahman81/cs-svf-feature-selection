"""Apply the number gate's expected values to a manuscript (Nov 17, 2026; runbook D-046 step 3/4).

Mechanical step only: every MISMATCH token is replaced by the gate's expected value, written in the printed
style (same decimals, leading zero dropped if it was, same sign convention and minus character, thousands
separators kept). Tokens are aligned with number_gate.csv by position (the gate's own tokenizer), so a
repeated number on one line is changed only where it was flagged. Words around a number are NOT changed:
every changed line is listed for review (p crossing .05, signs, "higher/lower", counts in prose).

Usage: python analysis/numbers/apply_gate.py <manuscript in> <gate csv> <manuscript out> <changes csv>
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import number_gate as ng  # noqa: E402


SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def fmt(printed: str, value: float) -> str:
    if "×10" in printed:                                   # p in scientific notation, one significant digit
        if value <= 0:
            return printed
        m, e = f"{value:.0e}".split("e")
        return f"{m}×10{str(int(e)).translate(SUP)}"
    out = _fmt(printed, value)
    digits = out.lstrip("+−-±").replace(",", "").replace(".", "")
    if "." in printed and digits and set(digits) == {"0"} and not printed[:1] in "+−-±":
        dec = len(out.split(".")[1]) if "." in out else 0  # an unsigned p or rate that rounds to zero
        return "< " + ("." + "0" * (dec - 1) + "1" if dec else "1")
    return out


def _fmt(printed: str, value: float) -> str:
    p = printed
    sign = p[0] if p and p[0] in "+−-±" else ""
    body = p[len(sign):]
    dec = len(body.split(".")[1]) if "." in body else 0
    s = f"{abs(value):,.{dec}f}" if "," in body else f"{abs(value):.{dec}f}"
    if body.startswith(".") and s.startswith("0."):
        s = s[1:]
    minus = "−" if sign in ("", "+", "±", "−") else "-"
    if value < 0 and float(s.replace(",", "") or 0) != 0:
        return minus + s
    return ("+" if sign in ("+", "−", "-") else "") + s


def main(src, gate, dst, log):
    text = Path(src).read_text(encoding="utf-8")
    lines = text.split("\n")
    T = list(ng.tokens(text))
    G = pd.read_csv(gate)
    assert len(T) == len(G) and all(str(t[5]) == str(p) for t, p in zip(T, G.printed)), "gate not aligned"
    edits, rows = {}, []
    for t, r in zip(T, G.itertuples()):
        if r.status != "MISMATCH":
            continue
        new = fmt(str(r.printed), float(r.expected))
        if new == str(r.printed):
            continue
        ln, s, e = t[0], t[3], t[4]
        edits.setdefault(ln, []).append((s, e, new))
        rows.append(dict(line=ln, section=r.section, table=r.table, printed=r.printed, new=new, context=r.context))
    for ln, es in edits.items():
        L = lines[ln - 1]
        for s, e, new in sorted(es, reverse=True):
            L = L[:s] + new + L[e:]
        lines[ln - 1] = L
    Path(dst).write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(rows).to_csv(log, index=False)
    print(f"{len(rows)} numbers changed on {len(edits)} lines -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
