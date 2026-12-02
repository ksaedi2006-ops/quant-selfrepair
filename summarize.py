#!/usr/bin/env python3
"""
Summarize result folders side by side. List the REFERENCE run first (highest precision):

  python summarize.py results/q8 results/q4 results/q3 results/q2

Each other run is compared against the reference with the tests used in the papers
this replicates: exact McNemar on paired pass/fail (arXiv 2611.02368 and 2503.07103),
with the discordant-pair odds ratio, and Fisher's exact test on the solve path
(one-shot vs. loop). Only problems actually run are counted. Saves summary.md.
"""
import json
import os
import statistics
import sys
from collections import Counter
from math import comb

# Failure categories named as in arXiv 2611.02368 (plus NoCode, which their agent setup can't produce)
CATEGORY = {"AssertionError": "Wrong answer", "SyntaxError": "Compilation error",
            "IndentationError": "Compilation error", "TabError": "Compilation error",
            "Timeout": "Time limit exceeded", "NoCode": "No code returned"}


def cat(etype):
    return CATEGORY.get(etype, "Runtime error")


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def fisher_exact(a, b, c, d):
    """Two-sided Fisher's exact test for the table [[a, b], [c, d]]."""
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
    if n == 0 or r1 == 0 or r2 == 0 or c1 == 0 or c1 == n:
        return 1.0
    p = lambda x: comb(r1, x) * comb(r2, c1 - x) / comb(n, c1)
    obs = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, c1 - r2), min(r1, c1) + 1) if p(x) <= obs * (1 + 1e-9)))


def load(folder):
    recs = {}
    with open(os.path.join(folder, "attempts.jsonl")) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if "attempts" not in r:  # first version of run_experiment.py
                    r["attempts"] = [a for a in (r.get("attempt1"), r.get("attempt2")) if a]
                recs[r["task_id"]] = r
    hidden = {}
    for name in ("first", "final"):
        path = os.path.join(folder, f"samples_{name}_eval_results.json")
        if not os.path.exists(path):
            sys.exit(f"Missing {path}. Did the scoring step at the end of run_experiment.py finish?")
        e = json.load(open(path))["eval"]
        hidden[name] = {t: (v[0] if isinstance(v, list) else v)["plus_status"] == "pass" for t, v in e.items()}
    info = {}
    ipath = os.path.join(folder, "run_info.json")
    if os.path.exists(ipath):
        info = json.load(open(ipath))
    return {"folder": folder, "recs": recs, "hidden": hidden, "info": info}


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else "n/a"


def gb(x):
    return f"{x / 1e9:.1f} GB" if x else "n/a"


def describe(run):
    recs, hid, info = run["recs"], run["hidden"], run["info"]
    ids = sorted(recs, key=lambda t: int(t.split("/")[1]))
    n = len(ids)
    att = lambda t: recs[t]["attempts"]
    one_shot = [t for t in ids if len(att(t)) == 1 and hid["final"][t]]
    loop = [t for t in ids if len(att(t)) > 1 and hid["final"][t]]
    retried = [t for t in ids if len(att(t)) > 1]
    fixed_visible = [t for t in retried if att(t)[-1]["visible_pass"]]
    walls = [att(t)[0]["wall_s"] for t in ids]
    tps = [att(t)[0]["tokens_per_s"] for t in ids if att(t)[0]["tokens_per_s"]]
    total = sum(a["wall_s"] for t in ids for a in att(t))
    solved = len(one_shot) + len(loop)
    run.update(ids=ids, one_shot=len(one_shot), loop=len(loop),
               first_fail=Counter(cat(att(t)[0]["error_type"]) for t in ids if not att(t)[0]["visible_pass"]),
               terminal_fail=Counter(cat(att(t)[-1]["error_type"]) for t in retried if not att(t)[-1]["visible_pass"]))
    bpw = info.get("bits_per_weight")
    return {
        "Model": recs[ids[0]]["model"] if ids else run["folder"],
        "Model file size": gb(info.get("file_bytes")),
        "Effective bits per weight": f"{bpw}" if bpw else "n/a",
        "Memory when loaded": gb(info.get("loaded_bytes")),
        "Problems run": str(n),
        "First attempt, hidden tests (pass@1)": pct(sum(hid["first"][t] for t in ids), n),
        "Final answer, hidden tests": pct(solved, n),
        "One-shot solves (no repair needed)": str(len(one_shot)),
        "Loop solves (needed 1+ repair rounds)": str(len(loop)),
        "Share of solves that needed the loop": f"{100 * len(loop) / solved:.1f}%" if solved else "n/a",
        "Problems that entered the repair loop": str(len(retried)),
        "Repairs passing visible tests": pct(len(fixed_visible), len(retried)),
        "...of which also pass hidden tests": pct(sum(hid["final"][t] for t in fixed_visible), len(fixed_visible)),
        "First attempts passing visible but failing hidden": str(sum(att(t)[0]["visible_pass"] and not hid["first"][t] for t in ids)),
        "Median seconds per first attempt": f"{statistics.median(walls):.1f}" if walls else "n/a",
        "Mean tokens per second": f"{statistics.mean(tps):.1f}" if tps else "n/a",
        "Total generation time (min)": f"{total / 60:.1f}",
        "Seconds of generation per solved problem": f"{total / solved:.1f}" if solved else "n/a",
    }


def compare(ref, other):
    common = [t for t in ref["ids"] if t in other["recs"]]
    lines = [f"**{other['folder']} vs. reference {ref['folder']}** ({len(common)} paired problems)"]
    for label, key in (("First attempt", "first"), ("Final answer", "final")):
        b = sum(ref["hidden"][key][t] and not other["hidden"][key][t] for t in common)
        c = sum(not ref["hidden"][key][t] and other["hidden"][key][t] for t in common)
        odds = f"{b / c:.2f}" if c else ("inf" if b else "n/a")
        lines.append(f"- {label}: reference-only passes {b}, this-run-only passes {c}, "
                     f"odds ratio {odds}, exact McNemar p = {mcnemar_exact(b, c):.3f}")
    p = fisher_exact(ref["one_shot"], ref["loop"], other["one_shot"], other["loop"])
    lines.append(f"- Solve path (one-shot vs. loop): reference {ref['one_shot']}/{ref['loop']}, "
                 f"this run {other['one_shot']}/{other['loop']}, Fisher exact p = {p:.3f}")
    return "\n".join(lines)


def table(title, first_col, runs, names, counters):
    keys = sorted(set().union(*counters))
    out = [f"\n## {title}\n", f"| {first_col} | " + " | ".join(names) + " |", "|---|" + "---|" * len(runs)]
    for k in keys:
        out.append(f"| {k} | " + " | ".join(str(c.get(k, 0)) for c in counters) + " |")
    if not keys:
        out.append("| (none) |" + " |" * len(runs))
    return out


def main():
    folders = sys.argv[1:]
    if not folders:
        sys.exit("Usage: python summarize.py results/q8 results/q4 [...]   (reference run first)")
    runs = [load(f) for f in folders]
    rows = [describe(r) for r in runs]
    names = [f"{r['Model']} ({os.path.basename(os.path.normpath(run['folder']))})" for r, run in zip(rows, runs)]

    out = ["## Results\n", "| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(rows)]
    for key in rows[0]:
        if key != "Model":
            out.append(f"| {key} | " + " | ".join(r[key] for r in rows) + " |")
    out += table("Why first attempts failed (visible tests)", "Category", runs, names, [r["first_fail"] for r in runs])
    out += table("Why problems were still failing after the repair loop", "Category", runs, names,
                 [r["terminal_fail"] for r in runs])
    if len(runs) > 1:
        out.append("\n## Paired comparisons against the reference run\n")
        out += [compare(runs[0], r) + "\n" for r in runs[1:]]
        if len(runs) > 2:
            out.append("p-values are not corrected for multiple comparisons; with several runs, apply Holm.")

    text = "\n".join(out) + "\n"
    print(text)
    with open("summary.md", "w") as f:
        f.write(text)
    print("Saved to summary.md")


if __name__ == "__main__":
    main()
