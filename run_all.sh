#!/bin/bash
# run_all.sh: set up and run the whole quantization experiment unattended.
#
#   bash ~/quant_selfrepair/run_all.sh
#
# 1. Installs Ollama into ~/Applications if it's missing (no admin password needed) and opens it.
# 2. Creates a Python environment and installs evalplus.
# 3. Runs a 5-problem check with the 4-bit model and stops if anything is wrong.
# 4. Runs q4, q2, q3 and q8 on all 164 problems, one model on disk at a time.
# 5. Writes the comparison table to ~/quant_selfrepair/summary.md.
#
# Safe to stop (Ctrl+C) and rerun: finished models are skipped and a half-done run resumes.
# Keep the Mac plugged in. The lid can stay open with the screen off; caffeinate stops sleep.

set -u
cd "$(dirname "$0")" || exit 1
DIR=$(pwd)
OLLAMA_URL=${OLLAMA_URL:-http://localhost:11434}
LIMIT=${LIMIT:-}                 # for testing only: run N problems per model
MODELS=(q4_K_M q2_K q3_K_M q8_0)  # q4 first so the quick check model is reused
FOLDER() { case "$1" in q4_K_M) echo q4;; q2_K) echo q2;; q3_K_M) echo q3;; q8_0) echo q8;; esac; }
TAG() { echo "qwen2.5-coder:7b-instruct-$1"; }
LOG="$DIR/run_all_log.txt"
exec > >(tee -a "$LOG") 2>&1

say()  { echo; echo "=== $(date '+%H:%M') $1"; }
die()  { echo; echo "STOPPED: $1"; echo "Full log: $LOG"; exit 1; }
free_gb() { df -k "$HOME" | awk 'NR==2 {printf "%d", $4/1048576}'; }
api_up() { curl -sf "$OLLAMA_URL/api/version" >/dev/null 2>&1; }

# ---------- 1. Ollama ----------
say "Checking Ollama"
if ! api_up; then
  APP=""
  for a in "/Applications/Ollama.app" "$HOME/Applications/Ollama.app"; do [ -d "$a" ] && APP="$a"; done
  if [ -z "$APP" ]; then
    echo "Ollama not found. Downloading it from ollama.com (about 200 MB)..."
    mkdir -p "$HOME/Applications"
    TMP=$(mktemp -d)
    curl -fL --progress-bar -o "$TMP/Ollama.zip" "https://ollama.com/download/Ollama-darwin.zip" \
      || die "Couldn't download Ollama. Install it from https://ollama.com/download, open it, then rerun this script."
    ditto -x -k "$TMP/Ollama.zip" "$HOME/Applications/" || die "Couldn't unzip Ollama. Install it from ollama.com instead."
    rm -rf "$TMP"
    APP="$HOME/Applications/Ollama.app"
  fi
  echo "Opening $APP (if it shows a welcome window, you can close it; it keeps running in the menu bar)."
  open "$APP"
  for _ in $(seq 1 60); do api_up && break; sleep 2; done
  api_up || die "Ollama didn't start. Open the Ollama app yourself, then rerun this script."
fi
echo "Ollama is running (version $(curl -s "$OLLAMA_URL/api/version" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("version"))'))."

pull() {
  echo "Downloading $1 ..."
  local out; out=$(curl -s "$OLLAMA_URL/api/pull" -d "{\"model\":\"$1\",\"stream\":false}")
  echo "$out" | grep -Eq '"status": *"success"' || die "Download of $1 failed: $out"
}
remove() { curl -s -X DELETE "$OLLAMA_URL/api/delete" -d "{\"model\":\"$1\"}" >/dev/null; }
have() { curl -s "$OLLAMA_URL/api/tags" | grep -q "\"$1\""; }
ensure_model() {  # free space needed: download size (if not downloaded yet) + 3 GB working room
  local t; t=$(TAG "$1")
  local size=0
  if ! have "$t"; then
    case "$1" in
      q2_K) size=3 ;;
      q3_K_M) size=4 ;;
      q4_K_M) size=5 ;;
      *) size=9 ;;
    esac
  fi
  local need=$((size + 3))
  [ "$(free_gb)" -ge "$need" ] || die "Only $(free_gb) GB free; need about $need GB for $t. Free up space, then rerun."
  [ "$size" -eq 0 ] || pull "$t"
}

# ---------- 2. Python environment ----------
say "Setting up Python"
python3 -c 'import sys; assert sys.version_info >= (3, 9)' 2>/dev/null \
  || die "Python 3.9+ isn't available. Run 'xcode-select --install', finish that install, then rerun."
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv || die "Couldn't create the Python environment."; fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -c 'import evalplus' 2>/dev/null || pip install -q evalplus || die "Couldn't install evalplus."
# python.org builds of Python on macOS ship without trusted certificates; use certifi's.
python -c 'import certifi' 2>/dev/null || pip install -q certifi || die "Couldn't install certifi."
SSL_CERT_FILE=$(python -m certifi) && export SSL_CERT_FILE
python -c 'import urllib.request; urllib.request.urlopen("https://github.com", timeout=20)' 2>/dev/null \
  || die "Python still can't make secure downloads. Check your internet connection, then rerun."
echo "Python environment ready."

complete() {  # a model's run is finished when all problems ran and both score files exist
  local f="results/$1" n=${LIMIT:-164}
  [ -f "$f/scored_ok" ] \
    && [ "$(grep -c . "$f/attempts.jsonl" 2>/dev/null || echo 0)" -ge "$n" ]
}
limit_flag() { [ -n "$LIMIT" ] && echo "--limit $LIMIT"; }

# ---------- 3. Quick check ----------
if ! complete q4 && [ ! -f results/test/scored_ok ]; then
  say "Quick check: 5 problems with the 4-bit model"
  ensure_model q4_K_M
  python run_experiment.py --model "$(TAG q4_K_M)" --out results/test --limit 5 --host "$OLLAMA_URL" \
    || die "The quick check crashed. Send Claude the lines above."
  [ -f results/test/scored_ok ] || die "The quick check didn't produce valid scores."
  echo "Quick check passed."
fi

# ---------- 4. Full runs ----------
for q in "${MODELS[@]}"; do
  f=$(FOLDER "$q"); t=$(TAG "$q")
  if complete "$f"; then echo "Skipping $t: already done."; continue; fi
  say "Running $t"
  # keep only this model on disk
  for other in "${MODELS[@]}"; do [ "$other" = "$q" ] || remove "$(TAG "$other")"; done
  ensure_model "$q"
  # shellcheck disable=SC2046
  caffeinate -i python run_experiment.py --model "$t" --out "results/$f" --host "$OLLAMA_URL" $(limit_flag) \
    || die "The $t run crashed. Rerun this script to resume, or send Claude the lines above."
  complete "$f" || die "The $t run finished without full scores. Rerun this script to resume."
done
remove "$(TAG q8_0)"

# ---------- 5. Compare ----------
say "Comparing (reference: q8)"
python summarize.py results/q8 results/q4 results/q3 results/q2
say "All done. Results: $DIR/summary.md   Log: $LOG"
