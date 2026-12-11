"""Shared helpers for the table-to-table translation experiments (Option C).

Factors studied:
  granularity : "table"   -> whole table translated in one request
                "section" -> one request per section, reassembled afterwards
  mask        : False/True -> technical spans (numbers, units, acronyms, brand
                names, the phone name) replaced by [[Tn]] placeholders before
                translation and restored afterwards
  think       : False/True -> model's reasoning / thinking mode
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results" / "outputs"

LANGS = {"te": "Telugu", "hi": "Hindi"}
DROP_KEYS = {"Page Context", "_metadata"}
HEADER = "_header"  # pseudo-section holding top-level string fields

# ------------------------------------------------------------------ settings
SETTINGS = {
    # name           granularity  mask   think
    "S1_base":        ("table",   False, False),
    "S2_section":     ("section", False, False),
    "S3_mask":        ("table",   True,  False),
    "S4_section_mask":("section", True,  False),
    "S5_think":       ("table",   False, True),
    "S6_mask_think":  ("table",   True,  True),
}


# ------------------------------------------------------------------ data
def load_table(path: Path) -> dict:
    """Load one record and drop non-table keys."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: v for k, v in d.items() if k not in DROP_KEYS}


def split_files(split: str) -> list[Path]:
    return sorted((DATA_DIR / split).glob("*.json"))


def flatten(table: dict) -> list[tuple[str, str, str]]:
    """Ordered list of (section, field, value) cells.

    Top-level string fields (Mobile Name, Release Date) go under HEADER.
    Alignment between source and translation is purely positional, so the
    translated table may use translated keys.
    """
    cells = []
    for k, v in table.items():
        if isinstance(v, dict):
            for f, x in v.items():
                cells.append((k, f, str(x)))
        else:
            cells.append((HEADER, k, str(v)))
    return cells


def shape(table: dict) -> list:
    """Structural signature: per top-level entry, None for a string or the
    number of fields for a section."""
    return [len(v) if isinstance(v, dict) else None for v in table.values()]


def sections_of(table: dict) -> list[tuple[str, dict]]:
    """Split a table into translation units for section granularity.
    Consecutive top-level strings are grouped into one unit."""
    units, header = [], {}
    for k, v in table.items():
        if isinstance(v, dict):
            if header:
                units.append((HEADER, header))
                header = {}
            units.append((k, {k: v}))
        else:
            header[k] = v
    if header:
        units.append((HEADER, header))
    return units


# ------------------------------------------------------------------ masking
# Brand / product words that must never be translated. Kept small on purpose;
# extend after looking at dev outputs (document any additions in the report).
DNT_WORDS = {
    "Qualcomm", "Snapdragon", "MediaTek", "Dimensity", "Helio", "Exynos",
    "Unisoc", "Tensor", "Kirin", "Apple", "Google", "Adreno", "Mali", "Kryo",
    "Cortex", "Immortalis", "PowerVR", "Xclipse", "Android", "iOS", "HarmonyOS",
    "HyperOS", "OriginOS", "ColorOS", "OxygenOS", "MagicOS", "One", "UI",
    "Gorilla", "Corning", "Victus", "Wi-Fi", "Bluetooth", "Glonass", "Galileo",
    "BDS", "QZSS", "NavIC", "Type-C", "microSDXC", "microSD", "Nano-SIM",
    "eSIM", "Dolby", "Atmos", "Hi-Res", "aptX", "Leica", "Hasselblad", "Zeiss",
}
UNIT_WORDS = {
    "mm", "cm", "in", "g", "oz", "mAh", "Wh", "W", "MP", "GB", "TB", "MB",
    "GHz", "MHz", "Hz", "nits", "ppi", "fps", "dB", "LUFS", "h", "min", "sec",
    "nm", "µm", "inches", "EUR", "USD", "INR", "GBP", "$", "€", "£", "₹",
}
_ACRONYM = re.compile(r"^[A-Z0-9][A-Z0-9+\-/.]*[A-Z0-9+]$|^[A-Z]$")
_HAS_DIGIT = re.compile(r"\d")
_PUNCT_ONLY = re.compile(r"^[/x×@~()\[\],:;.+\-%&*\"']+$")
PH = re.compile(r"\[\[T(\d+)\]\]")
_WORD = re.compile(r"\b[A-Za-z][a-z]{2,}\b")


def translatable(v: str) -> bool:
    """A cell that should contain target-language text after translation."""
    if v.strip() in {"Yes", "No"}:
        return True
    v = " ".join(t for t in re.split(r"[\s,;()/&+]+", v) if t not in DNT_WORDS)
    return any(w not in DNT_WORDS and w not in UNIT_WORDS for w in _WORD.findall(v))


def _is_tech(tok: str) -> bool:
    core = tok.strip("(),;:")
    if not core:
        return False
    return (
        bool(_HAS_DIGIT.search(core))
        or core in UNIT_WORDS
        or core in DNT_WORDS
        or bool(_ACRONYM.match(core))
    )


def mask_text(text: str, store: list[str], whole: bool = False) -> str:
    """Replace maximal runs of technical tokens with [[Tn]] placeholders.
    Punctuation-only tokens are absorbed only when they sit between two
    technical tokens. `store` collects the original spans (shared per table,
    so placeholder ids are unique within a table)."""
    if whole:
        store.append(text)
        return f"[[T{len(store) - 1}]]"
    toks = re.split(r"(\s+)", text)  # keep whitespace tokens
    words = [(i, t) for i, t in enumerate(toks) if t and not t.isspace()]
    tech = {i: _is_tech(t) for i, t in words}
    # absorb punctuation-only words sandwiched between tech words
    for j in range(1, len(words) - 1):
        i, t = words[j]
        if _PUNCT_ONLY.match(t) and tech[words[j - 1][0]] and tech[words[j + 1][0]]:
            tech[i] = True
    out, run = [], []

    def flush():
        if run:
            s = "".join(run)
            body = s.strip()
            ws_tail = s[len(s.rstrip()):]
            # keep an opening "(" and trailing ",;:" outside the placeholder
            lead = body[: len(body) - len(body.lstrip("("))]
            body = body[len(lead):]
            trail = body[len(body.rstrip(",;:")):]
            body = body[: len(body) - len(trail)]
            if body:
                store.append(body)
                out.append(f"{lead}[[T{len(store) - 1}]]{trail}{ws_tail}")
            else:
                out.append(s)
            run.clear()

    for i, t in enumerate(toks):
        if not t:
            continue
        if t.isspace():
            (run if run else out).append(t)
        elif tech.get(i):
            run.append(t)
        else:
            flush()
            out.append(t)
    flush()
    return "".join(out)


def mask_table(table: dict) -> tuple[dict, list[str]]:
    """Mask keys and values. The phone name is masked as one unit."""
    store: list[str] = []
    out = {}
    for k, v in table.items():
        mk = mask_text(k, store)
        if isinstance(v, dict):
            out[mk] = {mask_text(f, store): mask_text(str(x), store) for f, x in v.items()}
        else:
            out[mk] = mask_text(str(v), store, whole=(k == "Mobile Name"))
    return out, store


def unmask(obj, store: list[str], stats: dict):
    """Restore placeholders recursively; count found / unknown ids."""
    def rep(m):
        n = int(m.group(1))
        if n < len(store):
            stats["restored"] = stats.get("restored", 0) + 1
            stats.setdefault("seen", set()).add(n)
            return store[n]
        stats["unknown"] = stats.get("unknown", 0) + 1
        return m.group(0)

    if isinstance(obj, dict):
        return {unmask(k, store, stats): unmask(v, store, stats) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unmask(x, store, stats) for x in obj]
    if isinstance(obj, str):
        return PH.sub(rep, obj)
    return obj


# ------------------------------------------------------------------ prompts
SYSTEM = "You are an expert technical translator for Indian languages."


def build_prompt(table_json: dict, lang: str, masked: bool, unit_note: str = "") -> str:
    L = LANGS[lang]
    rules = [
        f"Translate the following mobile-phone specification table from English to {L}.",
        "Return ONLY a JSON object with exactly the same nesting, the same number of "
        "sections and the same number of fields in the same order.",
        f"Translate section names, field names and field values into natural {L}.",
        "Keep numbers, units, model numbers, chipset / brand / product names and "
        "standard technical acronyms (e.g. GSM, LTE, USB, NFC) exactly as in the source, "
        "in Latin script, with Western digits.",
        f"For common technical words that have no good {L} equivalent, transliterate them "
        f"into {L} script.",
    ]
    if masked:
        rules.append(
            "Tokens of the form [[T0]], [[T1]], ... are protected placeholders: copy each "
            "one exactly once, unchanged, at the grammatically correct position."
        )
    if unit_note:
        rules.append(unit_note)
    rules.append("Do not add explanations or markdown, output only the JSON.")
    return "\n".join(f"- {r}" for r in rules) + "\n\nTable:\n" + json.dumps(
        table_json, ensure_ascii=False, indent=1
    )


def build_back_prompt(table_json: dict, lang: str) -> str:
    L = LANGS[lang]
    return (
        f"- Translate the following {L} mobile-phone specification table into English.\n"
        "- Return ONLY a JSON object with exactly the same nesting, number of sections "
        "and fields, in the same order. No explanations, no markdown.\n\nTable:\n"
        + json.dumps(table_json, ensure_ascii=False, indent=1)
    )


# ------------------------------------------------------------------ parsing


def extract_json(text: str):
    """Pull the first balanced JSON object out of a model response.
    Uses object_pairs_hook to keep duplicate keys apart (models sometimes map
    two different source fields to the same translated key)."""
    if text is None:
        raise ValueError("empty response")
    if "</think>" in text:  # answer is whatever follows the reasoning block
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:  # reasoning never finished -> no answer at all
        raise ValueError("unterminated <think> block (reasoning ran out of tokens)")
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1], object_pairs_hook=_dedup)
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise ValueError("no JSON object found")


def _dedup(pairs):
    out = {}
    for k, v in pairs:
        kk, n = k, 2
        while kk in out:
            kk = f"{k} #{n}"
            n += 1
        out[kk] = v
    return out
