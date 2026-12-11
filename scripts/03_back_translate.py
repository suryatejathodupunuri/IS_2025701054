"""Round-trip evaluation: translate every forward output back to English with ONE
fixed back-translator (so all systems are judged by the same model).

  python scripts/03_back_translate.py --model gemma4-12b --split test

Reads  results/outputs/*/<split>/<lang>/<setting>/<id>.json
Writes results/outputs/*/<split>/<lang>/<setting>/back_<bt-tag>/<id>.json
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from common import OUT_DIR, SYSTEM, build_back_prompt, extract_json
from llm_client import DEFAULT_URLS, LLM

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="served back-translator, e.g. gemma4-12b")
ap.add_argument("--bt-tag", default="bt", help="name of the back-translation folder (back_<bt-tag>)")
ap.add_argument("--base-urls", default=DEFAULT_URLS)
ap.add_argument("--split", default="test")
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--max-tokens", type=int, default=4000)
ap.add_argument("--settings", nargs="+", default=None, help="only these settings (default: all)")
args = ap.parse_args()

llm = LLM(args.base_urls, args.model)
jobs = []
for f in sorted(OUT_DIR.glob(f"*/{args.split}/*/*/*.json")):
    if args.settings and f.parent.name not in args.settings:
        continue
    rec = json.loads(f.read_text(encoding="utf-8"))
    if rec.get("pred") is None:
        continue
    out = f.parent / f"back_{args.bt_tag}" / f.name
    if out.exists():
        continue
    jobs.append((rec, out))
print(f"{len(jobs)} back-translation jobs, back-translator = {llm.model}")


def run(job):
    rec, out = job
    r = llm.chat(SYSTEM, build_back_prompt(rec["pred"], rec["lang"]), think=False,
                 max_tokens=args.max_tokens)
    try:
        back, err = extract_json(r["content"]), None
    except ValueError as e:
        back, err = None, str(e)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"id": rec["id"], "back": back, "error": err, "call": r},
                              ensure_ascii=False, indent=1), encoding="utf-8")


with ThreadPoolExecutor(args.workers) as ex:
    for fut in tqdm(as_completed([ex.submit(run, j) for j in jobs]), total=len(jobs)):
        fut.result()
