#!/usr/bin/env python3
"""
GSMArena post-cutoff phone specification-table extractor.

Discovery starts at makers.php3 and follows manufacturer listing pagination.

Default inclusion rule:
  - GSMArena phone detail page has an explicit *Released* date
  - Released date is >= 2026-01-01 and <= today's date
  - Announced-only / coming-soon pages are excluded

Each phone is stored as one JSON file. Specifications are normalized into
category -> field -> value mappings, with adjacent context retained separately.
This is a research-oriented extractor; it does not bypass access controls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import sys
import time
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse, parse_qs, urlencode, urlunparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup, Tag
from dateutil import parser as date_parser
from tqdm import tqdm

BASE = "https://www.gsmarena.com"
DEFAULT_START = date(2026, 1, 1)
USER_AGENT = "IndependentStudyTableResearchBot/1.0 (academic research; contact: set-your-email)"
HEADERS = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}
SPEC_TABLE_SELECTORS = [
    "#specs-list table",
    "table.specs-phone",
    "div#specs-list table",
]
PHONE_LINK_RE = re.compile(r"^[a-z0-9_]+-\d+\.php$", re.I)
RELEASE_RE = re.compile(
    r"Released\s*:?\s*(\d{4})\s*,?\s*([A-Za-z]{3,9})\s+(\d{1,2})",
    re.I,
)


def clean_text(node) -> str:
    if node is None:
        return ""
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()


def canonical_url(url: str) -> str:
    p = urlparse(url)
    return urlunparse(("https", "www.gsmarena.com", p.path, "", "", ""))


class GSMArenaExtractor:
    def __init__(self, args):
        self.args = args
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.delay = args.delay
        self.robots = RobotFileParser()
        self.robots_url = urljoin(BASE, "/robots.txt")
        self.robots_ok = False
        self.seen_urls = set()
        self.log_dir = Path(args.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir = self.log_dir / "raw_html"
        if args.save_html:
            self.raw_dir.mkdir(parents=True, exist_ok=True)

    def initialize_robots(self):
        try:
            r = self.session.get(self.robots_url, timeout=self.args.timeout)
            r.raise_for_status()
            self.robots.parse(r.text.splitlines())
            self.robots_ok = True
            (self.log_dir / "robots.txt").write_text(r.text, encoding="utf-8")
        except Exception as exc:
            if not self.args.allow_if_robots_unavailable:
                raise RuntimeError(
                    f"Could not verify robots.txt ({exc}). Stopping by default. "
                    "Check the site manually; only then use --allow-if-robots-unavailable."
                )
            logging.warning("robots.txt unavailable; proceeding only because explicit override was supplied.")
            self.robots_ok = False

    def allowed(self, url: str) -> bool:
        if not self.robots_ok:
            return self.args.allow_if_robots_unavailable
        return self.robots.can_fetch(USER_AGENT, url) and self.robots.can_fetch("*", url)

    def get(self, url: str):
        url = canonical_url(url)
        if not self.allowed(url):
            logging.warning("Blocked by robots.txt; skipping %s", url)
            return None
        for attempt in range(self.args.retries):
            try:
                time.sleep(self.delay + random.uniform(0, self.args.jitter))
                response = self.session.get(url, timeout=self.args.timeout)
                if response.status_code in (403, 429):
                    raise RuntimeError(f"HTTP {response.status_code}; stopping to avoid stressing/accessing the site.")
                response.raise_for_status()
                if self.args.save_html:
                    name = hashlib.sha1(url.encode()).hexdigest() + ".html"
                    (self.raw_dir / name).write_text(response.text, encoding="utf-8")
                return response.text
            except Exception as exc:
                logging.warning("Fetch attempt %s/%s failed for %s: %s",
                                attempt + 1, self.args.retries, url, exc)
                if "HTTP 403" in str(exc) or "HTTP 429" in str(exc):
                    raise
                time.sleep(min(30, 2 ** attempt))
        return None

    @staticmethod
    def phone_links(soup: BeautifulSoup):
        """Extract actual device detail-page links from a listing page."""
        found = set()
        # Current GSMArena listings normally place devices in .makers > ul > li.
        # Keep a broader fallback for minor markup changes.
        anchors = soup.select(".makers a[href]") or soup.select(".section-body a[href]")
        for a in anchors:
            href = a.get("href", "").split("?", 1)[0]
            slug = href.rsplit("/", 1)[-1]
            if not PHONE_LINK_RE.fullmatch(slug):
                continue
            if re.search(r"-phones-\d+\.php$", slug, re.I):
                continue
            found.add(canonical_url(urljoin(BASE, href)))
        return found

    @staticmethod
    def pagination_urls(soup: BeautifulSoup, current_url: str):
        """Read pagination links from GSMArena's navigation block."""
        urls = set()
        nav = soup.select_one(".nav-pages")
        if nav:
            for a in nav.select("a[href]"):
                href = a.get("href", "")
                if href and not href.startswith("#"):
                    urls.add(canonical_url(urljoin(BASE, href)))
        next_link = soup.select_one("a.pages-next[href]")
        if next_link:
            urls.add(canonical_url(urljoin(BASE, next_link["href"])))
        urls.discard(canonical_url(current_url))
        return urls

    def discover_phone_urls(self):
        """Discover a bounded set of recent candidates from manufacturer page 1.

        We intentionally do NOT crawl every manufacturer's pagination. The
        manufacturer index is used only to find listing pages; one recent-first
        listing page per selected manufacturer supplies candidates. Candidate
        URLs are then ordered by their numeric GSMArena device ID (newer IDs
        tend to be newer entries, but this is only a prioritisation heuristic).
        Every accepted record is still verified against its detail-page
        Released date.
        """
        if self.args.seed_url:
            seeds = [self.args.seed_url]
        else:
            makers_url = urljoin(BASE, "/makers.php3")
            html = self.get(makers_url)
            if not html:
                logging.error("Could not fetch the GSMArena manufacturer index: %s", makers_url)
                return []

            soup = BeautifulSoup(html, "lxml")
            seeds = set()
            for a in soup.select("a[href]"):
                href = a.get("href", "").split("?", 1)[0]
                slug = href.rsplit("/", 1)[-1]
                if re.fullmatch(r"[a-z0-9_-]+-phones-\d+\.php", slug, re.I):
                    seeds.add(canonical_url(urljoin(BASE, href)))
            seeds = sorted(seeds)

        if not seeds:
            logging.error("No manufacturer listing links found; listing markup may have changed.")
            return []

        # Deterministically sample manufacturers for bounded pilot runs.
        if self.args.max_manufacturers > 0 and len(seeds) > self.args.max_manufacturers:
            rng = random.Random(self.args.seed)
            seeds = sorted(rng.sample(seeds, self.args.max_manufacturers))

        logging.info("Checking %d manufacturer listing pages (one page per manufacturer).", len(seeds))
        phones = set()
        for brand_url in tqdm(seeds, desc="Checking manufacturers"):
            listing_html = self.get(brand_url)
            if not listing_html:
                continue
            listing_soup = BeautifulSoup(listing_html, "lxml")
            phones.update(self.phone_links(listing_soup))

        # Numeric device IDs are a practical recency-prioritisation heuristic,
        # not proof of release date. The detail page remains authoritative.
        def device_id(url):
            match = re.search(r"-(\d+)\.php$", url)
            return int(match.group(1)) if match else -1

        ordered = sorted(phones, key=lambda u: (device_id(u), u), reverse=True)
        if self.args.max_candidates > 0:
            ordered = ordered[:self.args.max_candidates]
        logging.info("Collected %d unique candidates; capped at %d.",
                     len(phones), self.args.max_candidates)
        return ordered

    @staticmethod
    def extract_tables(soup: BeautifulSoup):
        candidates = []
        for selector in SPEC_TABLE_SELECTORS:
            candidates.extend(soup.select(selector))
        # De-duplicate by object identity and retain only specification tables.
        seen, result = set(), []
        for table in candidates:
            if id(table) in seen:
                continue
            seen.add(id(table))
            rows = table.find_all("tr")
            if rows and any("nfo" in (c.get("class") or []) for c in table.find_all(["td", "th"])):
                result.append(table)
        return result

    @staticmethod
    def table_to_key_values(table: Tag):
        """Convert a GSMArena spec table to {section: {field: value}}.

        GSMArena uses a th cell for a section (often with rowspan), followed by
        td.ttl / td.nfo cells for a field and its value. The active section is
        carried forward across rows covered by a rowspan.
        """
        result = {}
        active_section = "General"
        for tr in table.find_all("tr"):
            cells = tr.find_all(["th", "td"], recursive=False)
            if not cells:
                cells = [c for c in tr.find_all(["th", "td"])
                         if c.find_parent("tr") is tr]
            if not cells:
                continue

            section_cells = [c for c in cells if c.name == "th"]
            if section_cells:
                candidate = clean_text(section_cells[0])
                if candidate:
                    active_section = candidate

            label_cells = [c for c in cells if c.name == "td" and
                           ("ttl" in (c.get("class") or []))]
            value_cells = [c for c in cells if c.name == "td" and
                           ("nfo" in (c.get("class") or []))]

            # Fallback for markup changes: use the first two ordinary td cells.
            ordinary_td = [c for c in cells if c.name == "td"]
            if not label_cells and len(ordinary_td) >= 2:
                label_cells = [ordinary_td[0]]
                value_cells = ordinary_td[1:]
            if not label_cells or not value_cells:
                continue

            label = clean_text(label_cells[0]).rstrip(":")
            value = " | ".join(filter(None, (clean_text(c) for c in value_cells)))
            if not label or not value:
                continue
            section = result.setdefault(active_section, {})
            if label in section:
                # Preserve repeated labels rather than silently overwriting.
                prior = section[label]
                if isinstance(prior, list):
                    prior.append(value)
                else:
                    section[label] = [prior, value]
            else:
                section[label] = value
        return result

    @staticmethod
    def context_for_table(table: Tag, window: int = 5, char_limit: int = 300):
        """DOM adaptation of TableEval Appendix D's bounded up/down search."""
        def scan(direction):
            chunks, chars = [], 0
            cursor = table
            visited_blocks = 0
            ancestor_hops = 0
            while visited_blocks < window and ancestor_hops <= 4:
                sibling = (cursor.find_previous_sibling() if direction == "up"
                           else cursor.find_next_sibling())
                if sibling is None:
                    cursor = cursor.parent
                    if cursor is None:
                        break
                    ancestor_hops += 1
                    continue
                cursor = sibling
                if not isinstance(sibling, Tag):
                    continue
                visited_blocks += 1
                if sibling.name in {"script", "style", "nav", "footer", "header"}:
                    continue
                if (sibling.name in {"img", "figure", "video", "iframe"}
                        or sibling.find(["img", "figure", "video", "iframe"])):
                    break
                txt = clean_text(sibling)
                if not txt:
                    continue
                chunks.append(txt)
                chars += len(txt)
                if sibling.name in {"h1", "h2", "h3", "h4", "caption"}:
                    break
                if chars >= char_limit:
                    break
            if direction == "up":
                chunks.reverse()
            return " ".join(chunks)[:char_limit]
        return {"above": scan("up"), "below": scan("down"),
                "window_blocks": window, "character_limit": char_limit}

    @staticmethod
    def find_release_date(soup: BeautifulSoup):
        # Parse the Status row, not Announced. This deliberately excludes
        # announced-only devices and avoids confusing launch announcement date
        # with the actual release date.
        for tr in soup.select("#specs-list tr, table.specs-phone tr"):
            label = clean_text(tr.select_one("td.ttl, th"))
            value = clean_text(tr.select_one("td.nfo"))
            combined = f"{label} {value}"
            if re.search(r"\bStatus\b", label, re.I) or "Released" in value:
                m = RELEASE_RE.search(combined)
                if m:
                    try:
                        return date_parser.parse(
                            f"{m.group(1)} {m.group(2)} {m.group(3)}",
                            fuzzy=False
                        ).date(), combined
                    except (ValueError, OverflowError):
                        pass
        # Conservative fallback: only accept explicit Released wording.
        m = RELEASE_RE.search(clean_text(soup))
        if m:
            try:
                return date_parser.parse(
                    f"{m.group(1)} {m.group(2)} {m.group(3)}",
                    fuzzy=False
                ).date(), m.group(0)
            except (ValueError, OverflowError):
                pass
        return None, None

    @staticmethod
    def get_phone_title(soup: BeautifulSoup):
        h1 = soup.select_one("h1.specs-phone-name-title") or soup.find("h1")
        return clean_text(h1) or clean_text(soup.title)

    @staticmethod
    def family_key(title: str):
        # Conservative grouping heuristic for preventing close variants from
        # crossing splits. Human review of groups is still recommended.
        s = title.lower()
        s = re.sub(r"\b(5g|4g|global|international|china|india|edition)\b", "", s)
        s = re.sub(r"\b(pro|max|ultra|plus|mini|lite|fe|se)\b", "", s)
        s = re.sub(r"\([^)]*\)", "", s)
        return re.sub(r"[^a-z0-9]+", " ", s).strip()

    def extract_phone(self, url: str):
        html = self.get(url)
        if not html:
            return None
        soup = BeautifulSoup(html, "lxml")
        release_date, release_evidence = self.find_release_date(soup)
        if release_date is None:
            return {"excluded": True, "reason": "No explicit Released date", "url": url}
        if release_date < DEFAULT_START or release_date > date.today():
            return {"excluded": True, "reason": "Outside release-date window",
                    "release_date": release_date.isoformat(), "url": url}

        spec_tables = self.extract_tables(soup)
        if not spec_tables:
            return {"excluded": True, "reason": "No GSMArena specification table found",
                    "release_date": release_date.isoformat(), "url": url}

        title = self.get_phone_title(soup)
        specifications = {}
        table_context = []
        for idx, table in enumerate(spec_tables, start=1):
            parsed = self.table_to_key_values(table)
            for section, fields in parsed.items():
                target = specifications.setdefault(section, {})
                for field, value in fields.items():
                    if field in target:
                        prior = target[field]
                        target[field] = prior + ([value] if isinstance(prior, list) else [value])
                    else:
                        target[field] = value
            table_context.append({
                "table_id": f"spec_table_{idx:02d}",
                "caption": clean_text(table.find("caption")),
                "context": self.context_for_table(
                    table, self.args.context_window, self.args.context_chars
                ),
            })

        # Root-level, human-readable key/value structure. The mobile name is the
        # first key, followed by release date and then the original GSMArena
        # specification sections. Nested section -> field -> value relationships
        # are retained; repeated labels are represented as arrays.
        record = {
            "Mobile Name": title,
            "Release Date": release_date.isoformat(),
        }
        for section, fields in specifications.items():
            key = section
            if key in record:
                key = f"{section} (additional)"
            record[key] = fields

        # Keep page/table context and provenance after the specifications so
        # they do not interrupt the direct key/value specification layout.
        record["Page Context"] = table_context
        record["_metadata"] = {
            "schema_version": "1.2",
            "record_id": hashlib.sha1(url.encode()).hexdigest()[:12],
            "source": {
                "site": "GSMArena",
                "url": url,
                "retrieved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "release_date_evidence": release_evidence,
            },
            "release_year": release_date.year,
            "family_group": self.family_key(title),
            "extraction": {
                "method": "HTML specification tables mapped to nested category/field/value JSON",
                "context_window_blocks": self.args.context_window,
                "context_character_limit": self.args.context_chars,
                "preserves": [
                    "mobile name", "release date", "all detected specification sections",
                    "field labels", "field values", "nested section grouping",
                    "repeated field values", "table captions", "adjacent page context"
                ],
            },
            "quality_flags": {
                "manual_verification_required": True,
                "notes": [
                    "Only content represented in the fetched GSMArena HTML can be extracted.",
                    "Verify the record against its source page before treating it as gold-standard data."
                ]
            }
        }
        return record

    def write_record(self, record, split, index):
        out = Path(self.args.data_dir) / split
        out.mkdir(parents=True, exist_ok=True)
        filename = f"{split}_{index:03d}.json"
        (out / filename).write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def run(self):
        self.initialize_robots()
        candidates = self.discover_phone_urls()
        logging.info("Discovered %d candidate phone pages (hard candidate cap=%s).",
                     len(candidates), self.args.max_candidates)
        if not candidates:
            logging.error(
                "No device pages were discovered. Check <log-dir>/robots.txt, network access, "
                "and whether GSMArena has changed its listing markup. No dataset was collected."
            )
        (self.log_dir / "candidate_urls.txt").write_text(
            "\n".join(candidates), encoding="utf-8"
        )

        accepted, excluded = [], []
        for url in tqdm(candidates, desc="Checking phone pages"):
            try:
                item = self.extract_phone(url)
            except Exception as exc:
                logging.exception("Failed on %s: %s", url, exc)
                excluded.append({"url": url, "reason": f"error: {exc}"})
                continue
            if not item:
                excluded.append({"url": url, "reason": "fetch failed"})
            elif item.get("excluded"):
                excluded.append(item)
            else:
                accepted.append(item)
            if self.args.max_phones and len(accepted) >= self.args.max_phones:
                break

        # Stable group-level split: variants sharing a family key stay together.
        groups = defaultdict(list)
        for item in accepted:
            groups[item["_metadata"]["family_group"]].append(item)
        group_keys = sorted(groups)
        random.Random(self.args.seed).shuffle(group_keys)

        n = len(accepted)
        n_test = round(n * 0.15)
        n_dev = round(n * 0.15)
        targets = {"test": n_test, "dev": n_dev}
        assigned = {"train": [], "dev": [], "test": []}
        for key in group_keys:
            group = groups[key]
            if len(assigned["test"]) < targets["test"]:
                split = "test"
            elif len(assigned["dev"]) < targets["dev"]:
                split = "dev"
            else:
                split = "train"
            assigned[split].extend(group)

        # Clear only generated JSONs so reruns do not leave stale split files.
        for split in assigned:
            folder = Path(self.args.data_dir) / split
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.glob(f"{split}_*.json"):
                old.unlink()
            assigned[split].sort(key=lambda x: (x["Release Date"], x["Mobile Name"]))
            for i, record in enumerate(assigned[split], start=1):
                self.write_record(record, split, i)

        report = {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "release_date_rule": "2026-01-01 <= Released date <= run date",
            "candidate_pages": len(candidates),
            "max_candidates_setting": self.args.max_candidates,
            "max_manufacturers_setting": self.args.max_manufacturers,
            "accepted_records": len(accepted),
            "excluded_pages": len(excluded),
            "split_counts": {k: len(v) for k, v in assigned.items()},
            "split_method": "deterministic shuffled family-group split; approximate 70/15/15",
            "excluded_sample": excluded[:500],
        }
        (self.log_dir / "extraction_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logging.info("Finished. Accepted=%d; splits=%s; excluded=%d",
                     len(accepted), report["split_counts"], len(excluded))
        print(json.dumps({k: report[k] for k in
                          ["candidate_pages", "accepted_records", "excluded_pages", "split_counts"]},
                         indent=2))


def parse_args():
    p = argparse.ArgumentParser(description="Extract post-2025-12-31 GSMArena phone spec tables.")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--log-dir", default="logs/data_collection", help="Crawl reports, robots.txt and candidate URLs.")
    p.add_argument("--seed-url", default=None, help="Optional GSMArena listing/search URL.")
    p.add_argument("--max-phones", type=int, default=400,
                   help="Maximum accepted phones; use 0 for no cap.")
    p.add_argument("--max-listing-pages", type=int, default=1,
                   help="Retained for compatibility; discovery now uses one listing page per manufacturer.")
    p.add_argument("--max-manufacturers", type=int, default=0,
                   help="Manufacturers to sample; 0 includes all manufacturers.")
    p.add_argument("--max-candidates", type=int, default=2500,
                   help="Maximum detail pages to inspect; use 0 for no cap.")
    p.add_argument("--delay", type=float, default=2.0, help="Minimum seconds between requests.")
    p.add_argument("--jitter", type=float, default=0.7)
    p.add_argument("--timeout", type=int, default=25)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--context-window", type=int, default=5)
    p.add_argument("--context-chars", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-html", action="store_true", help="Save fetched HTML under <log-dir>/raw_html.")
    p.add_argument("--allow-if-robots-unavailable", action="store_true",
                   help="Explicitly allow running if robots.txt cannot be checked.")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )
    try:
        GSMArenaExtractor(args).run()
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        logging.error("%s", exc)
        sys.exit(1)
