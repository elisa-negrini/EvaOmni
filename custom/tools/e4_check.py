#!/usr/bin/env python3
"""Gate checks for the E4 jobs (custom/slurm/e4_gate.sbatch). Exit code 0 = pass, 1 = fail.

  python custom/tools/e4_check.py same RUN_A RUN_B
      same qa_ids, same status and bit-identical raw responses (determinism check, e.g. a
      rerun of an older deterministic run after a driver change, or max_num_seqs 1 vs 8);
      also the answer-letter log-probabilities, when both runs stored them.
  python custom/tools/e4_check.py ok RUN [RUN ...]
      every question recorded and answered (status ok, or error prompt_too_long), and every
      answer readable by the permissive parser.
  python custom/tools/e4_check.py opts RUN
      prints RUN's own run_qwen_omni.py options (from the command in its info.txt), shell-quoted,
      without --run-name / --resume / --description: to rerun it under another name.
"""
from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

CUSTOM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CUSTOM))
import score  # noqa: E402

OUT = CUSTOM / "output"


def subset_n(run: str) -> int | None:
    meta = score.read_run_meta(OUT / run) if (OUT / run / "info.txt").is_file() else None
    return meta["settings"]["subset_n"] if meta else None


def same(a: str, b: str) -> bool:
    ra, rb = score.load_outputs(OUT / a), score.load_outputs(OUT / b)
    if not ra or set(ra) != set(rb):
        print(f"FAIL same: different qa_ids ({len(ra)} vs {len(rb)})")
        return False
    bad = []
    for q in sorted(ra, key=int):
        x, y = ra[q], rb[q]
        if x.get("status") != y.get("status") or x.get("raw_response") != y.get("raw_response"):
            bad.append((q, "response"))
            continue
        for k in ("answer_logprobs", "forced_answer"):
            if k in x and k in y and json.dumps(x[k], sort_keys=True) != json.dumps(y[k], sort_keys=True):
                bad.append((q, k))
    print(f"{'PASS' if not bad else 'FAIL'} same {a} vs {b}: {len(ra)} questions, {len(bad)} differ"
          + (f" (first: {bad[:5]})" if bad else ""))
    return not bad


def ok(run: str) -> bool:
    n = subset_n(run)
    if n is None:
        print(f"FAIL ok {run}: no run folder / settings")
        return False
    recs = score.load_outputs(OUT / run)
    failed = [q for q, r in recs.items()
              if r.get("status") != "ok" and r.get("error_type") != "prompt_too_long"]
    unreadable = [q for q, r in recs.items() if r.get("status") == "ok"
                  and score.PARSERS["permissive"](r.get("raw_response", ""), r["qa_id"])[0] is None]
    good = len(recs) == n and not failed and not unreadable
    print(f"{'PASS' if good else 'FAIL'} ok {run}: recorded {len(recs)}/{n}, failed {failed[:5]}, "
          f"unreadable {len(unreadable)} {unreadable[:5]}")
    return good


def opts(run: str) -> str:
    line = next(l for l in (OUT / run / "info.txt").read_text(encoding="utf-8").splitlines()
                if l.startswith("command"))
    value = line.split(":", 1)[1].strip()
    args = shlex.split(json.loads(value) if value.startswith('"') else value)
    script = next(i for i, a in enumerate(args) if a.endswith("run_qwen_omni.py"))
    out, skip = [], False
    for a in args[script + 1:]:
        if skip:
            skip = False
        elif a in ("--run-name", "--resume", "--description"):
            skip = True
        else:
            out.append(a)
    return shlex.join(out)


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "same":
        return 0 if same(sys.argv[2], sys.argv[3]) else 1
    if len(sys.argv) >= 3 and sys.argv[1] == "ok":
        results = [ok(r) for r in sys.argv[2:]]
        return 0 if all(results) else 1
    if len(sys.argv) == 3 and sys.argv[1] == "opts":
        print(opts(sys.argv[2]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
