"""Bundle all code in the repo into one Markdown file for external review.

Includes every .py and .ps1 file under cssvf/, scripts/, tests/ and analysis/, plus run.py,
README.md, requirements.txt and .gitignore. Data, results and split files are not included.

Usage:  python analysis/tools/make_code_bundle.py <repo root> <output .md>
"""
import subprocess
import sys
from datetime import date
from pathlib import Path

root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
SECTIONS = [("Method package (cssvf/)", "cssvf", (".py",)),
            ("Runner", ".", ("run.py",)),
            ("Scripts (scripts/)", "scripts", (".py", ".ps1")),
            ("Tests (tests/)", "tests", (".py",)),
            ("Analysis (analysis/)", "analysis", (".py",))]
LANG = {".py": "python", ".ps1": "powershell", ".md": "markdown", ".txt": "text", "": "text"}


def head():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


files = []
for title, folder, exts in SECTIONS:
    base = root / folder
    if folder == ".":
        found = [root / e for e in exts if (root / e).exists()]
    else:
        found = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in exts and "__pycache__" not in p.parts)
    files.append((title, found))
extra = [root / n for n in ("README.md", "requirements.txt", ".gitignore") if (root / n).exists()]

lines = [f"# CS-SVF code bundle", "",
         f"*Generated {date.today().isoformat()} from the `cs-svf` repository at commit `{head()}` "
         f"(<repository URL>). It contains every code file in the repo, in the order listed in "
         f"the contents. Data, results and split files are not included.*", "", "## Contents", ""]
for title, fs in files:
    lines.append(f"- **{title}**: " + ", ".join(f"`{p.relative_to(root).as_posix()}`" for p in fs))
lines.append("- **Project files**: " + ", ".join(f"`{p.name}`" for p in extra))
for title, fs in files + [("Project files", extra)]:
    lines += ["", f"## {title}"]
    for p in fs:
        rel = p.relative_to(root).as_posix()
        lang = LANG.get(p.suffix, "text") if p.name != ".gitignore" else "text"
        body = p.read_text(encoding="utf-8", errors="replace").rstrip("\n")
        fence = "````" if "```" in body else "```"
        lines += ["", f"### `{rel}`", "", f"{fence}{lang}", body, fence]
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
n = sum(len(fs) for _, fs in files) + len(extra)
print(f"{n} files -> {out} ({out.stat().st_size / 1024:.0f} KB)")
