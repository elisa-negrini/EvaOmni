# Weekly reports

One folder per meeting with the professors, shown in the viewer
(`custom/tools/viewer.py` → 📅 Weekly):

```
weeks/<meeting date>/      e.g. weeks/2026-12-04/: everything done since the previous meeting
  diary.md                 chronological diary (written by Claude as things happen)
  highlights.md            the week's highlights (written by hand), shown on the week page
  report.md                longer report (optional), behind the 📄 Report button
  assets/                  html / png / csv files used by highlights.md and report.md
  scripts/                 scripts that build the assets from the run files (to rebuild them later)
```

New folder: `python custom/tools/reports.py new <meeting date> [<from date>]`.
`from` defaults to the day after the previous meeting.

## Rules

- **Folder name**: by default the date of the next Monday meeting. If the meeting moves or is
  skipped, the folder is renamed and `meeting:` updated. It always covers from the day after the
  previous meeting (`from:`) to the meeting day.
- **Diary**: an entry for every group of runs launched, result, relevant fix, decision, or open
  question. Run entries are updated when the runs finish or are scored.
- **Highlights**: written by hand; Claude edits them only when asked.
- **Report**: drafted by Claude from the diary before the meeting, if wanted.
- Everything in English.

## diary.md

```
---
meeting: 2026-12-04
from: 2026-11-30
title: one line summary of the week
---

### 2026-12-01 · 🚀 Runs — E0 field order
- Goal: ...
- Runs: `run_name`, ... (slurm job ids)
- Status: launched / finished / scored
- Notes: custom/NOTE.md section
```
Types: 🚀 Runs · 📊 Result · 🐛 Fix · 💡 Decision · ❓ To discuss.
The week page shows the entries newest first in a small scrollable box (with "Expand").

## highlights.md / report.md

Markdown, plus widget lines starting with `:::` (paths relative to the week folder;
lists in `[a, b]`; values with spaces in quotes). `<!-- comments -->` are not shown.

| widget | what it shows |
|---|---|
| `::: html assets/chart.html height=500` | a custom HTML page in a frame (Plotly / Chart.js / D3 from a CDN, data inline). The main way to add charts. `height=auto`: the frame fits its content (no empty space under short tables). Tables are as wide as their content (the viewer overrides `width:100%`); `wide=true` keeps the page's own widths |
| `::: image assets/fig.png caption="..."` | an image |
| `::: table assets/table.csv height=300` | a CSV as a table. `highlight=text`: light yellow background on the rows whose first column contains `text`. As wide as its columns; `wide=true` stretches it to the page |
| `::: runs_table runs=[run_a, run_b] parser=permissive` | runs with Acc. / C.G. / B.G.; click a row to open the run (no `parser` = all three) |
| `::: effects baseline=run_a runs=[run_b, run_c] parser=permissive` | Δ vs baseline with paired McNemar, and Acc. by level (no `parser` = a selector) |
| `::: video run=run_name qa_id=123 audio=model zoom=intervals` | one question: video, question box, timeline. `audio=original` plays the unmasked track; `zoom=whole` the whole video |
| `::: run run_a run_b` | buttons that open the runs in the explorer |
| `::: shuffled_examples assets/shuffled_examples.json` | examples of the shuffled runs: original, A and B side by side, with the strip of the pieces (`scripts/shuffled_examples.py` of 2027-01-04) |
| `::: masking_effects` | the audio-masking analysis of the masked-runs page |

HTML charts: keep them self-contained, so they still open months later. Load the libraries from
a CDN with an exact version (e.g. `https://cdn.plot.ly/plotly-2.35.2.min.js`) and put the data in
the file. When a chart comes from run data, put the script that writes it in `scripts/`. Videos go
through `::: video`, not inside the HTML: a frame cannot reach the video files.
