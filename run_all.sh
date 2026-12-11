#!/usr/bin/env bash
# Run the experiments against the llama.cpp servers that are currently reachable
# (see model_setup/README.md for serving the models). Every step is resumable.
#
#   bash run_all.sh --model1 qwen3.5-9b            # translate with model 1 (served now)
#   bash run_all.sh --model2 gemma4-12b            # translate with model 2, back-translate ALL
#                                                  # outputs with model 2, then evaluate
#   bash run_all.sh --eval-only                    # recompute scores and figures only
#
# Options:
#   --model1 NAME        served model name for model 1 (translation only)
#   --model2 NAME        served model name for model 2 (translation + back-translation judge)
#   --settings "S1 ..."  settings to run (default: all six; e.g. "S1_base S3_mask")
#   --langs "te hi"      target languages (default: te hi)
#   --split test         data split (default: test)
#   --no-think           skip the reasoning settings S5_think and S6_mask_think
#   --no-backtranslate   with --model2: skip back-translation / chrF++
#   --urls URL,URL       server URLs (default: http://127.0.0.1:8080,8081,8082)
#   --python PATH        Python interpreter (default: venv_is/bin/python, created on first run)
#   --eval-only          only run the evaluation and redraw the figures
set -euo pipefail
cd "$(dirname "$0")"

MODEL="" ROLE="" SETTINGS="S1_base S2_section S3_mask S4_section_mask S5_think S6_mask_think"
LANGS="te hi" SPLIT="test" THINK=1 BT=1 EVAL_ONLY=0
URLS="http://127.0.0.1:8080,http://127.0.0.1:8081,http://127.0.0.1:8082"
PY=""

usage() { sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model1) MODEL="$2" ROLE=1; shift 2 ;;
    --model2) MODEL="$2" ROLE=2; shift 2 ;;
    --settings) SETTINGS="$2"; shift 2 ;;
    --langs) LANGS="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --no-think) THINK=0; shift ;;
    --no-backtranslate) BT=0; shift ;;
    --urls) URLS="$2"; shift 2 ;;
    --python) PY="$2"; shift 2 ;;
    --eval-only) EVAL_ONLY=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 1 ;;
  esac
done

evaluate() {
  echo "=== evaluation ==="
  if compgen -G "results/outputs/*/$SPLIT/*/*/back_bt" >/dev/null; then
    $PY scripts/04_evaluate.py --split "$SPLIT" --bt-tag bt
  else
    $PY scripts/04_evaluate.py --split "$SPLIT"
  fi
  if [[ $SPLIT == test ]]; then $PY scripts/make_figures.py || echo "(figures skipped: matplotlib missing?)"; fi
  echo "scores: results/summary_${SPLIT}.csv, results/bootstrap_${SPLIT}.csv, results/per_table_${SPLIT}.csv"
}

if [[ -z $PY ]]; then
  if [[ ! -x venv_is/bin/python ]]; then
    echo "=== creating venv_is and installing req.txt (first run only) ==="
    python3 -m venv venv_is
    venv_is/bin/pip install -q --upgrade pip
    venv_is/bin/pip install -q -r req.txt
  fi
  PY=venv_is/bin/python
fi

if [[ $EVAL_ONLY == 1 ]]; then evaluate; exit 0; fi
[[ -n $MODEL ]] || { echo "give --model1 NAME, --model2 NAME or --eval-only" >&2; usage 1; }

FIRST=${URLS%%,*}
curl -sf "$FIRST/health" >/dev/null \
  || { echo "cannot reach $FIRST: are the servers running and the tunnel open? (model_setup/README.md)" >&2; exit 1; }

PLAIN=() THINKING=()
for s in $SETTINGS; do
  if [[ $s == *think* ]]; then [[ $THINK == 1 ]] && THINKING+=("$s"); else PLAIN+=("$s"); fi
done
COMMON=(--model "$MODEL" --base-urls "$URLS" --split "$SPLIT" --langs $LANGS)

if [[ ${#PLAIN[@]} -gt 0 ]]; then
  echo "=== $MODEL: settings without reasoning: ${PLAIN[*]} ==="
  $PY scripts/02_translate.py "${COMMON[@]}" --settings "${PLAIN[@]}"
fi
if [[ ${#THINKING[@]} -gt 0 ]]; then
  echo "=== $MODEL: reasoning settings (slowest): ${THINKING[*]} ==="
  $PY scripts/02_translate.py "${COMMON[@]}" --settings "${THINKING[@]}"
fi
echo "=== $MODEL: retry failed tables once ==="
$PY scripts/02_translate.py "${COMMON[@]}" --settings "${PLAIN[@]}" "${THINKING[@]}" --redo-failed

if [[ $ROLE == 2 && $BT == 1 ]]; then
  echo "=== back-translation of all models' outputs with $MODEL (settings without reasoning) ==="
  $PY scripts/03_back_translate.py --model "$MODEL" --base-urls "$URLS" --split "$SPLIT" --settings "${PLAIN[@]}"
fi
evaluate
if [[ $ROLE == 1 ]]; then
  echo "Model 1 done. Serve model 2 (model_setup/README.md), then: bash run_all.sh --model2 <name>"
fi
