#!/usr/bin/env python3
"""
Does quantization change how a code model solves problems: first try vs. repair loop?

Small-model, laptop-scale check of "Beyond Accuracy: How Quantization Affects Coding
Agents" (arXiv 2611.02368), on the benchmark used in "Smaller = Weaker?" (HumanEval+).

For each HumanEval+ problem:
  1. Ask the model (local Ollama server) to write the function.
  2. Run the problem's ORIGINAL HumanEval tests (the "visible" tests).
  3. If they fail, send the execution output back and ask for a fix, up to
     --max-repairs rounds (the paper allows up to 5 executor calls).
Then score the first attempt and the final answer on the much larger HumanEval+
suite (hidden from the model) with the official evalplus scorer.

Usage:
  python run_experiment.py --model qwen2.5-coder:7b-instruct-q4_K_M --out results/q4
  python run_experiment.py --model qwen2.5-coder:7b-instruct-q4_K_M --out results/test --limit 5

Paper-style sampling instead of greedy (run once per seed, into separate folders):
  python run_experiment.py --model ... --out results/q4_s1 --temperature 0.6 --top-p 0.9 --seed 1

A stopped run can be restarted with the same command: finished problems are skipped.
WARNING: this executes model-written Python on your machine (standard for code
benchmarks). Don't run it as an administrator.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from evalplus.data import get_human_eval_plus

PROMPT_TEMPLATE = (
    "Complete the following Python function. Respond with the complete function "
    "(including its signature and any imports it needs) in a single ```python code block.\n\n"
    "```python\n{prompt}```"
)
FEEDBACK_TEMPLATE = (
    "Your code failed when it was run against the provided tests. Execution output:\n```\n{error}\n```\n"
    "Fix the function. Respond with the complete corrected function in a single ```python code block."
)
FEEDBACK_MAX_CHARS = 2000  # same truncation as arXiv 2611.02368


def http_json(url, payload=None, timeout=600):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(host, model, messages, options, retries=6, wait_s=30):
    """Ask the model. If Ollama is briefly unavailable (e.g. restarting after an
    auto-update), wait and retry instead of stopping the whole run."""
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            resp = http_json(f"{host}/api/chat", {"model": model, "messages": messages, "stream": False, "options": options})
            break
        except (urllib.error.HTTPError, urllib.error.URLError, ConnectionError, TimeoutError) as e:
            transient = not isinstance(e, urllib.error.HTTPError) or e.code >= 500
            if not transient or attempt == retries:
                raise
            print(f"    Ollama not responding ({e}); retrying in {wait_s}s ({attempt + 1}/{retries})", flush=True)
            time.sleep(wait_s)
    wall = time.time() - t0
    gen_tokens = resp.get("eval_count", 0)
    gen_ns = resp.get("eval_duration", 0)
    return {
        "content": resp["message"]["content"],
        "wall_s": round(wall, 2),
        "gen_tokens": gen_tokens,
        "tokens_per_s": round(gen_tokens / (gen_ns / 1e9), 2) if gen_ns else None,
        "prompt_tokens": resp.get("prompt_eval_count", 0),
    }


def model_info(host, model):
    """Best-effort facts about the loaded model: file size, parameter count, effective
    bits per weight, and memory in use. Any piece that can't be read is left as None."""
    info = {"file_bytes": None, "parameter_count": None, "bits_per_weight": None,
            "quantization_label": None, "loaded_bytes": None, "ollama_version": None}
    try:
        for m in http_json(f"{host}/api/tags", timeout=20).get("models", []):
            if m.get("name") == model or m.get("model") == model:
                info["file_bytes"] = m.get("size")
                info["quantization_label"] = (m.get("details") or {}).get("quantization_level")
    except Exception:
        pass
    try:
        show = http_json(f"{host}/api/show", {"model": model}, timeout=20)
        info["parameter_count"] = (show.get("model_info") or {}).get("general.parameter_count")
        info["quantization_label"] = info["quantization_label"] or (show.get("details") or {}).get("quantization_level")
    except Exception:
        pass
    try:
        for m in http_json(f"{host}/api/ps", timeout=20).get("models", []):
            if m.get("name") == model or m.get("model") == model:
                info["loaded_bytes"] = m.get("size")
    except Exception:
        pass
    try:
        info["ollama_version"] = http_json(f"{host}/api/version", timeout=20).get("version")
    except Exception:
        pass
    if info["file_bytes"] and info["parameter_count"]:
        # File size includes a little metadata, so this is a slight overestimate.
        info["bits_per_weight"] = round(info["file_bytes"] * 8 / info["parameter_count"], 2)
    return info


def extract_code(text, entry_point):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    for b in blocks:
        if re.search(rf"def\s+{re.escape(entry_point)}\s*\(", b):
            return b
    if blocks:
        return blocks[0]
    return text if f"def {entry_point}" in text else ""


def prompt_imports(prompt):
    """Import lines from the problem prompt (e.g. `from typing import List`), so the
    model's code doesn't fail only because it left them out."""
    lines = []
    for line in prompt.splitlines():
        if line.startswith("def "):
            break
        if line.startswith(("import ", "from ")):
            lines.append(line)
    return "\n".join(lines)


def build_solution(code, prompt):
    if not code.strip():
        return ""  # no code in the response; recorded as NoCode
    imports = prompt_imports(prompt)
    return (imports + "\n\n" + code) if imports else code


def run_visible_tests(solution, test, entry_point, timeout_s):
    """Run the original HumanEval tests. Returns (passed, error_type, error_tail)."""
    if not solution.strip():
        return False, "NoCode", "No Python code block was found in the response."
    src = f"{solution}\n\n{test}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return False, "Timeout", "Execution timed out (possible infinite loop)."
    finally:
        os.unlink(path)
    if p.returncode == 0:
        return True, None, ""
    err = p.stderr.strip()
    last = err.splitlines()[-1] if err else ""
    m = re.match(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt))", last)
    etype = m.group(1).split(".")[-1] if m else "Other"
    tail = "\n".join(err.splitlines()[-15:]).replace(path, "solution.py")
    return False, etype, tail[-FEEDBACK_MAX_CHARS:]


def normalize(rec):
    """Accept records written by the first version of this script (attempt1/attempt2)."""
    if "attempts" not in rec:
        rec["attempts"] = [a for a in (rec.get("attempt1"), rec.get("attempt2")) if a]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="output folder, e.g. results/q4")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--limit", type=int, default=None, help="only run the first N problems")
    ap.add_argument("--max-repairs", type=int, default=3, help="repair rounds after a failed first attempt")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default). The paper used 0.6")
    ap.add_argument("--top-p", type=float, default=None, help="the paper used 0.9 with temperature 0.6")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-timeout", type=int, default=30, help="seconds per test run (paper: 30)")
    args = ap.parse_args()

    options = {"temperature": args.temperature, "seed": args.seed, "num_predict": 1024, "num_ctx": 8192}
    if args.top_p is not None:
        options["top_p"] = args.top_p

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "attempts.jsonl")
    done = set()
    if os.path.exists(log_path):
        with open(log_path) as f:
            done = {json.loads(l)["task_id"] for l in f if l.strip()}

    problems = list(get_human_eval_plus().values())
    if args.limit:
        problems = problems[: args.limit]

    print(f"Model: {args.model} | problems: {len(problems)} | already done: {len(done & {p['task_id'] for p in problems})}"
          f" | max repairs: {args.max_repairs} | temperature: {args.temperature}")
    start = time.time()
    info_written = False
    for i, prob in enumerate(problems, 1):
        tid = prob["task_id"]
        if tid in done:
            continue
        ep, prompt = prob["entry_point"], prob["prompt"]
        messages = [{"role": "user", "content": PROMPT_TEMPLATE.format(prompt=prompt)}]
        attempts = []
        for rnd in range(args.max_repairs + 1):
            r = chat(args.host, args.model, messages, options)
            sol = build_solution(extract_code(r["content"], ep), prompt)
            ok, etype, tail = run_visible_tests(sol, prob["test"], ep, args.test_timeout)
            attempts.append({"round": rnd, "solution": sol, "visible_pass": ok, "error_type": etype, "error": tail,
                             "wall_s": r["wall_s"], "gen_tokens": r["gen_tokens"], "tokens_per_s": r["tokens_per_s"]})
            if ok:
                break
            messages += [{"role": "assistant", "content": r["content"]},
                         {"role": "user", "content": FEEDBACK_TEMPLATE.format(error=tail)}]
        with open(log_path, "a") as f:
            f.write(json.dumps({"task_id": tid, "model": args.model, "attempts": attempts}) + "\n")

        if not info_written:  # the model is loaded now, so memory use can be read
            run_info = {"model": args.model, "options": options, "max_repairs": args.max_repairs,
                        "test_timeout_s": args.test_timeout, **model_info(args.host, args.model)}
            with open(os.path.join(args.out, "run_info.json"), "w") as f:
                json.dump(run_info, f, indent=2)
            info_written = True

        if attempts[0]["visible_pass"]:
            status = "pass"
        else:
            last = attempts[-1]
            status = f"fail ({attempts[0]['error_type']}) -> " + (
                f"fixed in round {last['round']}" if last["visible_pass"] else f"still failing after {last['round']} repairs")
        print(f"[{i:3d}/{len(problems)}] {tid:<14} {status:<52} {attempts[0]['wall_s']:6.1f}s"
              f"  (elapsed {(time.time() - start) / 60:5.1f} min)", flush=True)

    # evalplus needs an entry for all 164 problems; problems not run (e.g. with --limit)
    # get an empty solution, and summarize.py only counts the problems you actually ran.
    recs = {}
    with open(log_path) as f:
        for l in f:
            if l.strip():
                r = normalize(json.loads(l))
                recs[r["task_id"]] = r
    all_ids = list(get_human_eval_plus().keys())
    for name, idx in (("first", 0), ("final", -1)):
        with open(os.path.join(args.out, f"samples_{name}.jsonl"), "w") as f:
            for tid in all_ids:
                sol = recs[tid]["attempts"][idx]["solution"] if tid in recs else ""
                f.write(json.dumps({"task_id": tid, "solution": sol}) + "\n")

    print("\nScoring on HumanEval+ hidden tests with evalplus (first run builds a cache, can take a few minutes)...", flush=True)
    marker = os.path.join(args.out, "scored_ok")
    if os.path.exists(marker):
        os.remove(marker)
    # evalplus caps each test's memory with setrlimit(RLIMIT_AS), which macOS rejects
    # ("current limit exceeds maximum limit"), making every test fail. -1 disables the cap.
    env = {**os.environ, "EVALPLUS_MAX_MEMORY_BYTES": "-1"}
    for name in ("first", "final"):
        samples = os.path.join(args.out, f"samples_{name}.jsonl")
        stale = samples.replace(".jsonl", "_eval_results.json")
        if os.path.exists(stale):
            os.remove(stale)  # evalplus reuses old results otherwise
        subprocess.run(["evalplus.evaluate", "humaneval", "--samples", samples, "--i_just_wanna_run"], check=False, env=env)

    # Sanity check: the original tests are part of HumanEval+, so first attempts that passed the
    # visible tests should also pass evalplus's base tests. If none do, the scorer itself broke.
    results = os.path.join(args.out, "samples_first_eval_results.json")
    visible = [t for t in recs if recs[t]["attempts"][0]["visible_pass"]]
    ok = os.path.exists(results)
    if ok and visible:
        ev = json.load(open(results))["eval"]
        base = sum((ev[t][0] if isinstance(ev[t], list) else ev[t])["base_status"] == "pass" for t in visible)
        print(f"Sanity check: {base}/{len(visible)} first attempts that passed the visible tests also pass evalplus's base tests.")
        ok = base >= 0.8 * len(visible)
    if not ok:
        for name in ("first", "final"):
            p = os.path.join(args.out, f"samples_{name}_eval_results.json")
            if os.path.exists(p):
                os.remove(p)
        sys.exit("SCORING FAILED: the scorer did not run correctly (see errors above). "
                 "Generated code is saved; rerunning will only redo the scoring.")
    open(marker, "w").write("ok\n")
    print(f"\nDone. Now run:  python summarize.py {args.out}")


if __name__ == "__main__":
    main()
