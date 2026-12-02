"""Source resolver and comparison rules for the manuscript number gate.

A source spec names one value in a tracked file:
  csv:PATH?FILTERS#COLUMN       one row of a CSV (exactly one row must match the filters)
  AGG(csv:PATH?FILTERS#COLUMN)  an aggregate over the matching rows; AGG is one of
                                median, mean, min, max, sum, count, q25, q75, nunique
  s6:SECTION|TABLE|ROW|COLUMN   one value of section6_values.csv (written by section6_numbers.py)
  md:PATH#REGEX                 the first capture group of the first match in a text/markdown file
  code:PATH#REGEX               a design constant: the first capture group in a code file
  py:NAME                       a derived value computed by claims.PY[NAME](resolver) from tracked files
FILTERS are joined with "&": col=val, col!=val, col~regex, col>x, col<x, col>=x, col<=x.
"""
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

S6 = "analysis_final_v2/section6_values.csv"
AGG = {"median": np.median, "mean": np.mean, "min": np.min, "max": np.max, "sum": np.sum,
       "count": len, "q25": lambda v: np.quantile(v, .25), "q75": lambda v: np.quantile(v, .75),
       "nunique": lambda v: len(set(v))}


class Resolver:
    def __init__(self, root):
        self.root = Path(root)
        self._csv, self._txt = {}, {}
        self.py = {}

    def csv(self, path):
        if path not in self._csv:
            self._csv[path] = pd.read_csv(self.root / path)
        return self._csv[path]

    def txt(self, path):
        if path not in self._txt:
            self._txt[path] = (self.root / path).read_text(encoding="utf-8").replace("\r\n", "\n")
        return self._txt[path]

    def rows(self, path, filters):
        d = self.csv(path)
        for f in [f for f in filters.split("&") if f]:
            m = re.match(r"^(.+?)(!=|>=|<=|=|~|>|<)(.*)$", f)
            col, op, val = m.groups()
            s = d[col]
            if op in ("=", "!="):
                num = pd.to_numeric(pd.Series([val]), errors="coerce").iloc[0]
                if pd.api.types.is_numeric_dtype(s) and not pd.isna(num):
                    mask = np.isclose(s.astype(float), float(num))
                else:
                    mask = s.astype(str) == val
                d = d[mask if op == "=" else ~mask]
            elif op == "~":
                d = d[s.astype(str).str.contains(val, regex=True)]
            else:
                d = d[{">": s > float(val), "<": s < float(val), ">=": s >= float(val), "<=": s <= float(val)}[op]]
        return d

    def get(self, spec):
        """Return (value, normalized source, error or None)."""
        try:
            m = re.match(r"^(\w+)\((.*)\)$", spec)
            if m and m.group(1) in AGG:
                inner = m.group(2)
                path, filt, col = _split_csv(inner)
                d = self.rows(path, filt)
                if d.empty:
                    return None, spec, f"no rows match {filt}"
                v = d[col].to_numpy() if m.group(1) != "count" else d.index.to_numpy()
                return float(AGG[m.group(1)](v)), spec, None
            kind, rest = spec.split(":", 1)
            if kind == "csv":
                path, filt, col = _split_csv(spec)
                d = self.rows(path, filt)
                if len(d) != 1:
                    return None, spec, f"{len(d)} rows match"
                return float(d[col].iloc[0]), spec, None
            if kind == "s6":
                sec, tab, row, col = rest.split("|")
                d = self.csv(S6)
                d = d[(d.section == sec) & (d.table == tab) & (d.row.astype(str) == row) & (d.column.astype(str) == col)]
                if len(d) != 1:
                    return None, f"{S6} [{rest}]", f"{len(d)} rows match"
                return float(d.value.iloc[0]), f"{S6} [{rest}]", None
            if kind in ("md", "code"):
                path, rx = rest.split("#", 1)
                mm = re.search(rx, self.txt(path), flags=re.M)
                if not mm:
                    return None, spec, "pattern not found"
                g = mm.group(1)
                return (g if g.count(".") >= 2 else float(g.replace(",", "").replace("_", ""))), spec, None
            if kind == "py":
                v, src = self.py[rest](self)
                return float(v), f"py:{rest} <- {src}", None
            return None, spec, f"unknown source kind {kind}"
        except FileNotFoundError as e:
            return None, spec, f"missing file {Path(e.filename).name}"
        except Exception as e:          # noqa: BLE001  report, never crash the gate
            return None, spec, f"{type(e).__name__}: {e}"


def _split_csv(spec):
    head, col = spec.split(":", 1)[1].rsplit("#", 1)
    path, _, filt = head.partition("?")
    return path, filt, col


def parse_printed(raw):
    s = raw.replace("−", "-").replace("±", "").replace(",", "").replace("+", "")
    m = re.match(r"^(-?)(\d+(?:\.\d+)?)×10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)$", s)
    if m:
        sup = m.group(3).translate(str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789"))
        return float(m.group(1) + m.group(2)) * 10 ** int(sup), None
    if re.match(r"^-?\d+(?:\.\d+)?e-?\d+$", s):
        return float(s), None
    s = s.rstrip("%")
    dec = len(s.split(".")[1]) if "." in s else 0
    return float(s), dec


def agrees(raw, value, c):
    """Compare a printed token with its source value under claim c. Returns (ok, expected string)."""
    if isinstance(value, str) or raw.count(".") >= 2:           # version string: exact text
        return raw == str(value), str(value)
    printed, dec = parse_printed(raw)
    v = value * c.scale
    if c.absval:
        v, printed = abs(v), abs(printed)
    if dec is None:                       # scientific notation: same leading digit and exponent
        exp = f"{v:.0e}"
        return (f"{printed:.0e}" == exp) if c.cmp == "eq" else _ineq(c.cmp, v, printed), exp
    half = 0.5 * 10 ** -dec
    exp = f"{v:,.{dec}f}" if c.cmp != "approx" else f"{v:,.{max(dec, 3)}f}"
    if c.cmp == "eq":
        return abs(v - printed) <= half * (1 + 1e-9) + 1e-12, exp
    if c.cmp == "approx":
        return abs(v - printed) <= max(c.tol * abs(printed), half), exp
    if c.cmp in ("ge", "le", "gt", "lt"):
        rv = round(v, dec) if c.cmp in ("ge", "le") else v
        return _ineq(c.cmp, rv, printed), exp
    raise ValueError(c.cmp)


def _ineq(op, v, x):
    return {"lt": v < x, "le": v <= x + 1e-12, "gt": v > x, "ge": v >= x - 1e-12}[op]
