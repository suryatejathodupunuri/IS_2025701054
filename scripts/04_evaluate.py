"""Automatic, reference-free evaluation of all runs in results/outputs/.

  python scripts/04_evaluate.py --split test [--bt-tag gemma4]

Metrics per (model, lang, setting):
  parse_ok        table produced valid JSON (all units)
  shape_ok        same sections / fields / order as the source
  -- cell metrics, over shape_ok tables, positional alignment --
  num_keep        cells whose source digit-groups all appear in the output
                  (native Telugu/Devanagari digits are normalised first)
  native_digits   cells where the model switched to native digits
  dnt_keep        brand names / acronyms (e.g. Snapdragon, LTE, USB) kept verbatim
  untranslated    translatable cells left with no target-script characters
  latin_ratio     share of Latin letters in translatable cells (code-mixing)
  key_untrans     field names left untranslated
  -- masking --
  ph_missing      placeholders the model dropped (per table, masked settings only)
  -- round trip (needs 03_back_translate.py) --
  rt_chrf         chrF++ of back-translation vs English source (table level)
  -- cost --
  out_tokens, latency_s   per table, summed over calls
Also writes per-table scores and paired bootstrap tests of every setting against S1_base.
"""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from common import DNT_WORDS, OUT_DIR, ROOT, flatten, translatable

try:
    from sacrebleu.metrics import CHRF
    CHRF_PP = CHRF(word_order=2)
except ImportError:  # round-trip metric is skipped
    CHRF_PP = None

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--bt-tag", default=None, help="back-translator tag used in 03 (enables rt_chrf)")
ap.add_argument("--boot", type=int, default=1000)
args = ap.parse_args()

SCRIPT = {"te": (0x0C00, 0x0C7F), "hi": (0x0900, 0x097F)}
NATIVE_DIG = {**{chr(0x0C66 + i): str(i) for i in range(10)},
              **{chr(0x0966 + i): str(i) for i in range(10)}}
DIGITS = re.compile(r"\d+(?:\.\d+)?")
ACR = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")


def n_script(s, lang):
    lo, hi = SCRIPT[lang]
    return sum(lo <= ord(c) <= hi for c in s)


def n_latin(s):
    return sum(("a" <= c.lower() <= "z") for c in s)


def dnt_tokens(v):
    toks = set(ACR.findall(v))
    toks |= {w for w in re.findall(r"[A-Za-z][\w\-]+", v) if w in DNT_WORDS}
    return toks


def table_text(t):
    return "\n".join(f"{f}: {v}" for _, f, v in flatten(t))


def cell_metrics(src, pred, lang):
    s_cells, p_cells = flatten(src), flatten(pred)
    m = defaultdict(list)
    for (ss, sf, sv), (_, pf, pv) in zip(s_cells, p_cells):
        pv_norm = "".join(NATIVE_DIG.get(c, c) for c in pv)
        sd = Counter(DIGITS.findall(sv))
        if sd:
            m["num_keep"].append(not (sd - Counter(DIGITS.findall(pv_norm))))
            m["native_digits"].append(any(c in NATIVE_DIG for c in pv))
        dt = dnt_tokens(sv)
        if dt:
            m["dnt_keep"].append(sum(t in pv for t in dt) / len(dt))
        if translatable(sv):
            m["untranslated"].append(n_script(pv, lang) == 0)
            tot = n_latin(pv) + n_script(pv, lang)
            if tot:
                m["latin_ratio"].append(n_latin(pv) / tot)
        if translatable(sf):
            m["key_untrans"].append(n_script(pf, lang) == 0)
    return {k: mean(v) for k, v in m.items() if v}


rows, per_table = [], defaultdict(dict)  # per_table[(tag,lang,setting)][id] = metrics
for d in sorted(OUT_DIR.glob(f"*/{args.split}/*/*")):
    if not d.is_dir() or d.name.startswith("back_"):
        continue
    tag, _, lang, setting = d.relative_to(OUT_DIR).parts
    agg = defaultdict(list)
    for f in sorted(d.glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        tm = {}
        calls = rec.get("calls", [])
        tm["out_tokens"] = sum(c.get("usage", {}).get("completion_tokens", 0) for c in calls)
        tm["latency_s"] = sum(c.get("latency_s", 0) for c in calls)
        tm["parse_ok"] = rec.get("pred") is not None and not rec.get("errors")
        tm["shape_ok"] = bool(rec.get("shape_ok")) and tm["parse_ok"]
        if "mask_stats" in rec:
            tm["ph_missing"] = rec["mask_stats"]["missing"]
        if tm["shape_ok"]:
            tm.update(cell_metrics(rec["source"], rec["pred"], lang))
        if args.bt_tag and CHRF_PP and rec.get("pred") is not None:
            bf = d / f"back_{args.bt_tag}" / f.name
            if bf.exists():
                b = json.loads(bf.read_text(encoding="utf-8"))
                if b.get("back"):
                    tm["rt_chrf"] = CHRF_PP.sentence_score(
                        table_text(b["back"]), [table_text(rec["source"])]).score
        per_table[(tag, lang, setting)][rec["id"]] = tm
        for k, v in tm.items():
            agg[k].append(float(v))
    row = {"model": tag, "lang": lang, "setting": setting, "n": len(per_table[(tag, lang, setting)])}
    row.update({k: round(mean(v), 4) for k, v in agg.items()})
    rows.append(row)

if not rows:
    raise SystemExit(f"no outputs found under {OUT_DIR}/*/{args.split}")

res = ROOT / "results"
res.mkdir(exist_ok=True)
cols = ["model", "lang", "setting", "n", "parse_ok", "shape_ok", "num_keep", "native_digits",
        "dnt_keep", "untranslated", "latin_ratio", "key_untrans", "ph_missing", "rt_chrf",
        "out_tokens", "latency_s"]
with open(res / f"summary_{args.split}.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

with open(res / f"per_table_{args.split}.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, ["model", "lang", "setting", "id"] + cols[4:], extrasaction="ignore")
    w.writeheader()
    for (tag, lang, setting), tabs in per_table.items():
        for tid, tm in tabs.items():
            w.writerow({"model": tag, "lang": lang, "setting": setting, "id": tid,
                        **{k: float(v) for k, v in tm.items()}})

print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
for r in rows:
    print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")

# ---------------------------------------------------------- paired bootstrap vs S1
# Metrics missing for a table (e.g. shape failure) are excluded pairwise.
rng = random.Random(0)
boot_rows = []
for (tag, lang, setting), tabs in per_table.items():
    base = per_table.get((tag, lang, "S1_base"))
    if setting == "S1_base" or not base:
        continue
    for metric in ["shape_ok", "num_keep", "dnt_keep", "untranslated", "rt_chrf"]:
        pairs = [(tabs[i][metric], base[i][metric]) for i in tabs
                 if i in base and metric in tabs[i] and metric in base[i]]
        if len(pairs) < 5:
            continue
        diffs = [float(a) - float(b) for a, b in pairs]
        obs = mean(diffs)
        bs = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(args.boot))
        lo, hi = bs[int(0.025 * args.boot)], bs[int(0.975 * args.boot) - 1]
        boot_rows.append({"model": tag, "lang": lang, "setting": setting, "metric": metric,
                          "n_pairs": len(pairs), "delta_vs_S1": round(obs, 4),
                          "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4),
                          "significant": lo > 0 or hi < 0})
if boot_rows:
    with open(res / f"bootstrap_{args.split}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(boot_rows[0]))
        w.writeheader()
        w.writerows(boot_rows)
print(f"\nwrote results/summary_{args.split}.csv, per_table_{args.split}.csv and bootstrap_{args.split}.csv")
