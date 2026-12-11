"""Forward translation EN -> {te, hi} for the Option C settings.

  python scripts/02_translate.py --model qwen3.5-9b --split test

Outputs: results/outputs/<tag>/<split>/<lang>/<setting>/<id>.json  (resumable: existing
successful files are skipped; use --redo-failed to retry failures).
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from common import (OUT_DIR, SETTINGS, SYSTEM, build_prompt, extract_json, load_table,
                    mask_table, sections_of, shape, split_files, unmask)
from llm_client import DEFAULT_URLS, LLM

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="served model name, e.g. qwen3.5-9b")
ap.add_argument("--tag", default=None, help="name used in output paths (default: derived from --model)")
ap.add_argument("--base-urls", default=DEFAULT_URLS)
ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
ap.add_argument("--langs", nargs="+", default=["te", "hi"])
ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
ap.add_argument("--limit", type=int, default=0, help="only first N tables (0 = all)")
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--max-tokens", type=int, default=6000)
ap.add_argument("--max-tokens-think", type=int, default=12000)
ap.add_argument("--redo-failed", action="store_true")
ap.add_argument("--think-temperature", type=float, default=0.6,
                help="sampling temperature for thinking settings (greedy reasoning loops)")
args = ap.parse_args()
args.tag = args.tag or args.model.replace(":", "-").replace("/", "_")

llm = LLM(args.base_urls, args.model)
print("model:", llm.model)
files = split_files(args.split)
if args.limit:
    files = files[: args.limit]


def translate_one(path, lang, setting):
    gran, mask, think = SETTINGS[setting]
    src = load_table(path)
    inp, store = mask_table(src) if mask else (src, [])
    units = [("ALL", inp)] if gran == "table" else sections_of(inp)
    max_tok = args.max_tokens_think if think else args.max_tokens

    rec = {"id": path.stem, "model": llm.model, "lang": lang, "setting": setting,
           "decoding": {"temperature": args.think_temperature if think else 0.0},
           "source": src, "pred": None, "calls": [], "errors": []}
    merged = {}
    for name, unit in units:
        resp = llm.chat(SYSTEM, build_prompt(unit, lang, masked=mask), think, max_tok,
                        temperature=args.think_temperature if think else 0.0)
        rec["calls"].append({"unit": name, **resp})
        try:
            out = extract_json(resp["content"])
        except ValueError as e:
            rec["errors"].append(f"{name}: parse error ({e}); finish={resp['finish_reason']}")
            continue
        if gran == "section" and len(out) != len(unit):
            rec["errors"].append(f"{name}: unit has {len(out)} top-level keys, expected {len(unit)}")
        for k, v in out.items():
            kk, n = k, 2
            while kk in merged:  # two sections translated to the same name
                kk, n = f"{k} #{n}", n + 1
            merged[kk] = v

    if rec["errors"] and not merged:
        return rec
    if mask:
        st = {}
        merged = unmask(merged, store, st)
        rec["mask_stats"] = {"n_placeholders": len(store),
                             "restored": st.get("restored", 0),
                             "missing": len(store) - len(st.get("seen", set())),
                             "unknown": st.get("unknown", 0)}
    rec["pred"] = merged
    rec["shape_ok"] = shape(merged) == shape(src)
    return rec


jobs = []
for lang in args.langs:
    for setting in args.settings:
        d = OUT_DIR / args.tag / args.split / lang / setting
        d.mkdir(parents=True, exist_ok=True)
        for p in files:
            f = d / f"{p.stem}.json"
            if f.exists():
                old = json.loads(f.read_text(encoding="utf-8"))
                if old.get("pred") is not None and not old.get("errors"):
                    continue
                if not args.redo_failed:
                    continue
            jobs.append((p, lang, setting, f))

print(f"{len(jobs)} jobs to run")


def run(job):
    p, lang, setting, f = job
    try:
        rec = translate_one(p, lang, setting)
    except Exception as e:  # server down etc. -> record failure, keep going
        rec = {"id": p.stem, "lang": lang, "setting": setting, "pred": None,
               "errors": [f"fatal: {e}"], "calls": []}
    f.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


fails = 0
with ThreadPoolExecutor(args.workers) as ex:
    for fut in tqdm(as_completed([ex.submit(run, j) for j in jobs]), total=len(jobs)):
        r = fut.result()
        if r["pred"] is None or r.get("errors"):
            fails += 1
print(f"done; {fails} jobs with errors (re-run with --redo-failed to retry)")
