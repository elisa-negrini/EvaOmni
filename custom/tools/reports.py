#!/usr/bin/env python3
"""Weekly reports in custom/reports/weeks/<meeting date>/ (read by custom/tools/viewer.py).

One folder per meeting with the professors; it holds everything done since the previous
meeting:
  diary.md       front matter (meeting, from, title) + chronological entries "### date · type — title"
  highlights.md  the week's highlights (written by hand): markdown + "::: widget" blocks
  report.md      longer report (optional, secondary): same syntax
  assets/        html / png / csv files the blocks point to
  scripts/       scripts that generate the assets from the run files
Conventions and widget syntax: custom/reports/README.md.

CLI (from the repository root):
  python custom/tools/reports.py                 # print the current (latest) week
  python custom/tools/reports.py new 2026-12-14  # create the folder of the next meeting
"""
from __future__ import annotations

import re
import shlex
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

CUSTOM = Path(__file__).resolve().parents[1]
REPORTS = CUSTOM / "reports"
WEEKS = REPORTS / "weeks"
OUT = CUSTOM / "output"

DIARY_TYPES = {"🚀": "Runs", "📊": "Result", "🐛": "Fix", "💡": "Decision", "❓": "To discuss"}


@dataclass
class Week:
    dir: Path
    meeting: date
    start: date  # the "from" field: day after the previous meeting
    title: str

    @property
    def name(self) -> str:
        return self.dir.name

    @property
    def label(self) -> str:
        return f"{self.meeting:%a %d %b %Y}"


# ------------------------------------------------------------------ parsing
def split_front_matter(text: str) -> tuple[dict, str]:
    """('---' key: value lines '---', rest). Values are strings; '# ...' comments dropped."""
    m = re.match(r"\A---\s*\n(.*?)\n---\s*\n?", text, re.S)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        line = re.sub(r"\s+#.*$", "", line).strip()
        if ":" in line and not line.startswith("#"):
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"\'')
    return meta, text[m.end():]


def strip_comments(md: str) -> str:
    return re.sub(r"<!--.*?-->", "", md, flags=re.S)


def diary_entries(text: str) -> list[dict]:
    """Entries of a diary body, in file order: {date, kind, title, heading, body}."""
    body = strip_comments(split_front_matter(text)[1])
    out = []
    for chunk in re.split(r"(?m)^### ", body)[1:]:
        heading, _, rest = chunk.partition("\n")
        m = re.match(r"(\d{4}-\d{2}-\d{2})\s*·\s*(\S+)\s*(?:[\w ]+?)?\s*—\s*(.*)", heading.strip())
        out.append({"date": m.group(1) if m else "", "kind": m.group(2) if m else "",
                    "title": m.group(3).strip() if m else heading.strip(),
                    "heading": heading.strip(), "body": rest.strip()})
    return out


def _value(v: str):
    v = v.strip()
    if v.startswith("[") and v.endswith("]"):
        return [x.strip().strip('"\'') for x in v[1:-1].split(",") if x.strip()]
    if re.fullmatch(r"-?\d+", v):
        return int(v)
    return v.strip('"\'')


def parse_args(s: str) -> tuple[list, dict]:
    """'a.png height=400 runs=[x, y] caption="two words"' -> (['a.png'], {...})."""
    s = re.sub(r"\[([^\]]*)\]", lambda m: "[" + m.group(1).replace(" ", "") + "]", s)  # no spaces in lists
    pos, kw = [], {}
    for tok in shlex.split(s):
        if "=" in tok and re.match(r"^\w+=", tok):
            k, v = tok.split("=", 1)
            kw[k] = _value(v)
        else:
            pos.append(_value(tok))
    return pos, kw


def blocks(md: str) -> list[tuple]:
    """Markdown with '::: widget args' lines -> [('md', text) | ('widget', name, pos, kw), ...]."""
    out, buf = [], []
    for line in strip_comments(md).splitlines():
        m = re.match(r"^:::\s*(\w+)\s*(.*)$", line)
        if m:
            if "".join(buf).strip():
                out.append(("md", "\n".join(buf)))
            buf = []
            out.append(("widget", m.group(1), *parse_args(m.group(2))))
        else:
            buf.append(line)
    if "".join(buf).strip():
        out.append(("md", "\n".join(buf)))
    return out


# ------------------------------------------------------------------ weeks
def _date(s: str, default: date) -> date:
    try:
        return date.fromisoformat(s)
    except (TypeError, ValueError):
        return default


def load_week(d: Path) -> Week | None:
    try:
        folder_date = date.fromisoformat(d.name)
    except ValueError:
        return None
    diary = d / "diary.md"
    meta = split_front_matter(diary.read_text(encoding="utf-8"))[0] if diary.exists() else {}
    meeting = _date(meta.get("meeting"), folder_date)
    return Week(d, meeting, _date(meta.get("from"), meeting - timedelta(days=6)), meta.get("title", ""))


def weeks() -> list[Week]:
    """All weeks, newest meeting first."""
    ws = [w for d in WEEKS.iterdir() if d.is_dir() and (w := load_week(d))] if WEEKS.is_dir() else []
    return sorted(ws, key=lambda w: w.meeting, reverse=True)


def current_week() -> Week | None:
    ws = weeks()
    return ws[0] if ws else None


def runs_in_period(week: Week) -> list[tuple[str, str]]:
    """(started, run name) of the runs in custom/output/ started from week.start to week.meeting."""
    sys.path.insert(0, str(CUSTOM))
    from runinfo import read_run_meta
    out = []
    for d in OUT.iterdir():
        if not d.is_dir() or d.name.startswith("_"):
            continue
        meta = read_run_meta(d)
        started = str((meta or {}).get("run", {}).get("started", ""))
        try:
            day = datetime.fromisoformat(started).date()
        except ValueError:
            continue
        if week.start <= day <= week.meeting:
            out.append((started, d.name))
    return sorted(out)


# ------------------------------------------------------------------ templates / CLI
DIARY_TEMPLATE = """---
meeting: {meeting}
from: {start}      # day after the previous meeting
title:             # one line, filled in when the week takes shape
---
<!--
Diary, written by Claude as things happen. One entry per event, newest at the bottom:
### YYYY-MM-DD · <type> — <short title>
types: 🚀 Runs · 📊 Result · 🐛 Fix · 💡 Decision · ❓ To discuss
- Goal / What: ...
- Runs: `run_name`, ... (slurm job ids)
- Status / Outcome: ...
- Notes: custom/NOTE.md section, if any
-->
"""

HIGHLIGHTS_TEMPLATE = """<!--
Highlights of this week, written by hand. Markdown, plus one widget per line:
  ::: html assets/chart.html height=500        custom HTML (Plotly / Chart.js from a CDN, data inline)
  ::: image assets/fig.png caption="..."
  ::: table assets/table.csv
  ::: runs_table runs=[run_a, run_b] parser=permissive
  ::: effects baseline=run_a runs=[run_b, run_c] parser=permissive
  ::: video run=run_name qa_id=123 audio=model zoom=intervals
  ::: run run_name
  ::: masking_effects                          the audio-masking analysis of the masked-runs page
Paths are relative to this folder. Full syntax: custom/reports/README.md
-->
"""

REPORT_TEMPLATE = """<!-- Longer report for the meeting (optional). Same syntax as highlights.md. -->
"""


def new_week(meeting: date, start: date | None = None) -> Path:
    prev = current_week()
    if start is None:
        start = prev.meeting + timedelta(days=1) if prev else meeting - timedelta(days=6)
    d = WEEKS / meeting.isoformat()
    if d.exists():
        raise SystemExit(f"{d} already exists")
    (d / "assets").mkdir(parents=True)
    (d / "scripts").mkdir()
    (d / "diary.md").write_text(DIARY_TEMPLATE.format(meeting=meeting, start=start), encoding="utf-8")
    (d / "highlights.md").write_text(HIGHLIGHTS_TEMPLATE, encoding="utf-8")
    (d / "report.md").write_text(REPORT_TEMPLATE, encoding="utf-8")
    return d


def main(argv: list[str]) -> None:
    if argv[:1] == ["new"] and len(argv) >= 2:
        start = date.fromisoformat(argv[2]) if len(argv) > 2 else None
        print(new_week(date.fromisoformat(argv[1]), start))
    elif not argv:
        w = current_week()
        print(f"{w.dir}  (from {w.start} to the meeting of {w.meeting})" if w else "no weeks yet")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
