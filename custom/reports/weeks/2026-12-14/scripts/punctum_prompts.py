"""Highlights 7.1, "One list or two?": the two prompt wordings side by side.

Writes assets/punctum_prompts.html: one box with PunctumOmni's plain-text prompt (runs C and P1),
one with our JSON prompt (runs P2 and a-v-ans). Each box shows the one-list version; lines that
only the one-list version has are marked "1", lines that only the two-list version has are marked
"2". The texts are the exact templates the runs used (run_qwen_omni.run_prompt_template), with
{question} / {options} / {last_letter} left as placeholders.

Run: python custom/reports/weeks/2026-12-14/scripts/punctum_prompts.py
"""
from __future__ import annotations
import difflib
import html
import sys
import textwrap
import types
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
sys.path.insert(0, str(CUSTOM))
import run_qwen_omni as R  # noqa: E402


def template(**kw) -> str:
    a = types.SimpleNamespace(**{"prompt_style": "repository", "input_mode": "av", "field_order": "ans-v-a",
                                 "drop_evidence": None, **kw})
    return R.run_prompt_template(a)


def clean(t: str, json_braces: bool) -> list[str]:
    t = textwrap.dedent(t).strip("\n")
    if json_braces:  # str.format escapes in our template
        t = t.replace("{{", "{").replace("}}", "}")
    return t.rstrip().splitlines()


def box(title: str, sub: str, one: list[str], two: list[str]) -> str:
    rows = []
    for d in difflib.ndiff(one, two):
        tag, line = d[:2], d[2:]
        if tag == "? ":
            continue
        cls, mark = {"  ": ("", ""), "- ": ("one", "1"), "+ ": ("two", "2")}[tag]
        rows.append(f"<div class='ln {cls}'><span class='mk'>{mark}</span>{html.escape(line) or '&nbsp;'}</div>")
    return (f"<div class='box'><div class='t'>{title}</div><div class='s'>{sub}</div>"
            f"<div class='code'>{''.join(rows)}</div></div>")


theirs = box("Their wording (plain text)", "runs: one interval = C, two lines = P1; free generation",
             clean(template(prompt_style="punctum"), False), clean(template(prompt_style="punctum2"), False))
ours = box("Our wording (JSON)", "runs: one list = P2, two lists = a-v-ans; constrained JSON decoding",
           clean(template(field_order="e-ans"), True), clean(template(field_order="a-v-ans"), True))

CSS = """
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e5e7eb;--one:#fff4c2;--two:#dbeafe}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#efefef;--muted:#9c9c9c;--line:#30363d;--one:#4a3f10;--two:#1e3a5f}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:14px}
.legend{font-size:12px;color:var(--muted);margin:0 0 8px}
.legend span{margin-right:16px;white-space:nowrap}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.wrap{display:flex;gap:14px;align-items:flex-start;flex-wrap:wrap}
.box{flex:1 1 380px;border:1px solid var(--line);border-radius:8px;padding:10px 12px;min-width:0}
.t{font-weight:600}.s{font-size:12px;color:var(--muted);margin:2px 0 8px}
.code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;line-height:1.45}
.ln{white-space:pre-wrap;word-break:break-word;padding:0 4px 0 22px;position:relative;border-radius:2px}
.mk{position:absolute;left:4px;color:var(--muted);font-size:11px}
.one{background:var(--one)}.two{background:var(--two)}
"""
page = (f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>"
        "<div class='legend'><span><span class='sw' style='background:var(--one)'></span>1 = only in the one-list version</span>"
        "<span><span class='sw' style='background:var(--two)'></span>2 = only in the two-list version</span>"
        "<span>unmarked = the same in both</span></div>"
        f"<div class='wrap'>{theirs}{ours}</div></body></html>")
out = WEEK / "assets" / "punctum_prompts.html"
out.write_text(page, encoding="utf-8")
print("wrote", out)
