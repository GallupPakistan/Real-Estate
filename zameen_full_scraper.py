"""
Zameen.com Scraper — Robust XPath + Fallback Link Collector
--------------------------------------------------------------
Handles the fact that different cities/areas render differently:
  - Big cities: root page -> list of areas -> sub-areas -> ads
  - Small cities: root page might show ads DIRECTLY, no area breakdown at all
  - Some areas: sub-area container missing/empty even though it's a branch
  - Some areas: ads container missing/empty even though it's a leaf

Strategy for EVERY page (root or nested area page), in this order:
  1. Look for sub-areas using the confirmed XPath. If empty, try the
     alternate (root-style) XPath. If still empty, fall back to scanning
     the WHOLE page for any link matching the area-URL pattern.
  2. If no sub-areas found by any method, look for ads using the confirmed
     XPath. If empty, fall back to scanning the WHOLE page for any link
     matching the ad-URL pattern.
  3. If neither is found, the page is logged as "unknown" and skipped
     (this should be rare with the fallbacks in place).

This means: a small city whose root page shows ads directly (no area
breakdown) is automatically treated as a single leaf and scraped right away
— no special-casing needed.

Install first:
    pip install requests beautifulsoup4 lxml

Run in Jupyter:
    from zameen_full_scraper import run_all
    run_all()   # runs all cities in CITIES (Karachi excluded)

    from zameen_full_scraper import run
    run(city="Lahore", city_id=1, category="Homes", workers=10)
"""

import re
import csv
import time
import random
import argparse
import threading
from urllib.parse import urljoin
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from lxml import html as lxml_html

BASE_URL = "https://www.zameen.com"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

LISTING_URL_RE = re.compile(r"/Property/[^\"']+?-(\d+)-(\d+)-\d+\.html")
AREA_URL_RE = re.compile(r"^/[^/]+/[^_/]+_[^\"']+?-(\d+)-1\.html$")  # /{category}/{City}_{slug}-{areaId}-1.html

FIELDNAMES = ["listing_id", "area_id", "url", "area_name", "city", "category", "found_at"]

# Confirmed XPaths (tried first, most precise); generic fallbacks kick in
# automatically if these don't match anything on a given page.
SUB_AREAS_XPATH = '//*[@id="body-wrapper"]/main/div[3]/div[2]/div[3]/div[2]'
ROOT_AREAS_XPATH = '//*[@id="__next"]/main/div[2]/div'
ADS_XPATH = '//*[@id="body-wrapper"]/main/div[3]/div[2]/div[4]/div[1]/ul'

from zameen_http import Session  # curl_cffi (Chrome fingerprint) - needed since Cloudflare blocks plain requests
_session = Session()

_csv_lock = threading.Lock()
_progress_lock = threading.Lock()

DEFAULT_DELAY_RANGE = (0.3, 0.8)


def polite_sleep(delay_range):
    time.sleep(random.uniform(*delay_range))


def fetch(url, max_retries=6, delay_range=DEFAULT_DELAY_RANGE):
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = _session.get(url, headers=HEADERS, timeout=15)
            if resp.status_code in (403, 429, 503):
                wait = min(30, 2 ** attempt) + random.uniform(0, 2)
                print(f"    [rate-limited status={resp.status_code}] backing off {wait:.0f}s "
                      f"(attempt {attempt}/{max_retries}) — {url}")
                time.sleep(wait)
                last_error = requests.exceptions.HTTPError(f"status {resp.status_code}")
                continue
            resp.raise_for_status()
            return resp.text
        except requests.exceptions.HTTPError:
            raise
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError) as e:
            last_error = e
            wait = min(20, 1.5 ** attempt) + random.uniform(0, 1)
            time.sleep(wait)
    raise last_error


# ---------------------------------------------------------------------------
# EXTRACTION HELPERS (work on any lxml element — a specific container OR
# the whole page tree, used as a fallback)
# ---------------------------------------------------------------------------

def _extract_area_links(elem):
    results = []
    seen_ids = set()
    for a in elem.xpath(".//a[@href]"):
        href = a.get("href")
        if not href:
            continue
        m = AREA_URL_RE.match(href)
        if not m:
            continue
        area_id = m.group(1)
        if area_id in seen_ids:
            continue
        seen_ids.add(area_id)
        text = a.text_content().strip()
        name = re.sub(r"\s*\(\d+\)\s*$", "", text).strip()
        if not name:
            continue
        results.append({"area_id": area_id, "name": name, "url": urljoin(BASE_URL, href)})
    return results


def _extract_ad_links(elem):
    found = {}
    for a in elem.xpath(".//a[@href]"):
        href = a.get("href")
        if not href:
            continue
        # Guard against share-button links (Facebook/Twitter/WhatsApp) that
        # embed a real Zameen /Property/ URL as a query parameter, e.g.
        # "https://www.facebook.com/sharer/sharer.php?u=https://www.zameen.com/Property/...html"
        # — re.search() would match the EMBEDDED url and give us the wrong
        # (facebook.com) href. Only accept hrefs that actually start with
        # "/Property/" (relative) or "https://www.zameen.com/Property/".
        if not (href.startswith("/Property/") or href.startswith(f"{BASE_URL}/Property/")):
            continue
        m = LISTING_URL_RE.search(href)
        if not m:
            continue
        listing_id, area_id = m.groups()
        if listing_id not in found:
            found[listing_id] = {"listing_id": listing_id, "area_id": area_id, "url": urljoin(BASE_URL, href)}
    return list(found.values())


def extract_ads_from_page(tree):
    """Try the specific ads container first, fall back to whole-page scan."""
    ad_nodes = tree.xpath(ADS_XPATH)
    if ad_nodes:
        links = _extract_ad_links(ad_nodes[0])
        if links:
            return links
    return _extract_ad_links(tree)  # fallback: scan everything


def classify_page(html):
    """
    Returns ("branch", [sub_areas]) or ("leaf", [ad_links]) or ("unknown", []).

    Priority order (most reliable signal first):
      1. Specific ads container (ADS_XPATH) -> if it has real ad links,
         this page IS a leaf, full stop. Checked first because it's the
         most distinctive/reliable signal — a container specifically
         holding property-ad cards is unlikely to appear on a pure
         area-directory page.
      2. Specific sub-areas container (SUB_AREAS_XPATH) -> branch.
      3. Alternate root-style areas container (ROOT_AREAS_XPATH) -> branch.
      4. Generic whole-page ad-link scan -> leaf.
      5. Generic whole-page area-link scan (LAST resort — this one is
         greedy and can pick up footer/nav links like "Popular searches"
         that happen to match the area-URL pattern, so it only runs if
         nothing more specific matched anything at all).
    """
    tree = lxml_html.fromstring(html)

    # 1) Most reliable signal: the specific ads container
    ad_nodes = tree.xpath(ADS_XPATH)
    if ad_nodes:
        links = _extract_ad_links(ad_nodes[0])
        if links:
            return "leaf", links

    # 2) Specific sub-areas container
    sub_nodes = tree.xpath(SUB_AREAS_XPATH)
    if sub_nodes:
        sub_areas = _extract_area_links(sub_nodes[0])
        if sub_areas:
            return "branch", sub_areas

    # 3) Alternate root-style container
    root_nodes = tree.xpath(ROOT_AREAS_XPATH)
    if root_nodes:
        sub_areas = _extract_area_links(root_nodes[0])
        if sub_areas:
            return "branch", sub_areas

    # 4) Generic whole-page ad scan (structure differs from what we expected)
    ad_links = _extract_ad_links(tree)
    if ad_links:
        return "leaf", ad_links

    # 5) LAST resort — greedy whole-page area scan
    sub_areas = _extract_area_links(tree)
    if sub_areas:
        return "branch", sub_areas

    return "unknown", []


# ---------------------------------------------------------------------------
# RECURSIVE TREE CRAWL
# ---------------------------------------------------------------------------

_crawl_stats = {"branches": 0, "leaves": 0, "areas_visited": 0}


def crawl_area_tree(area, visited_ids, leaf_areas, delay_range, depth=0, max_depth=8):
    if area["area_id"] in visited_ids:
        return
    visited_ids.add(area["area_id"])
    _crawl_stats["areas_visited"] += 1

    try:
        html = fetch(area["url"], delay_range=delay_range)
    except Exception as e:
        print("  " * depth + f"[error] {area['name']}: {e}")
        return
    polite_sleep(delay_range)

    if depth >= max_depth:
        tree = lxml_html.fromstring(html)
        ad_links = _extract_ad_links(tree)
        if ad_links:
            print("  " * depth + f"[leaf, forced at max depth] {area['name']}")
            leaf_areas.append(area)
            _crawl_stats["leaves"] += 1
        else:
            print("  " * depth + f"[dropped, max depth reached, no ads found] {area['name']}")
        return

    kind, items = classify_page(html)

    if kind == "branch":
        _crawl_stats["branches"] += 1
        print("  " * depth + f"[branch] {area['name']} -> {len(items)} sub-areas")
        for sub in items:
            crawl_area_tree(sub, visited_ids, leaf_areas, delay_range, depth + 1, max_depth)
    elif kind == "leaf":
        _crawl_stats["leaves"] += 1
        print("  " * depth + f"[leaf]   {area['name']}  "
              f"(running total: {_crawl_stats['leaves']} leaves found so far)")
        leaf_areas.append(area)
    else:
        print("  " * depth + f"[unknown] {area['name']} — nothing found, skipping (check manually if this happens a lot)")

    # Periodic checkpoint so it's clear the crawl is alive and progressing
    if _crawl_stats["areas_visited"] % 25 == 0:
        print(f"  --- checkpoint: {_crawl_stats['areas_visited']} area-pages visited, "
              f"{_crawl_stats['branches']} branches, {_crawl_stats['leaves']} leaves so far ---")


# ---------------------------------------------------------------------------
# LISTINGS + PAGINATION
# ---------------------------------------------------------------------------

def collect_links_from_leaf(area_url, delay_range, max_pages=500):
    """
    Returns (links, complete). complete=False means we gave up due to a
    persistent error — caller should NOT mark this area as fully done.
    """
    all_links = []
    seen_ids = set()
    prefix = area_url.rsplit("-1.html", 1)[0]
    consecutive_empty = 0
    complete = True

    for page_num in range(1, max_pages + 1):
        page_url = f"{prefix}-{page_num}.html"
        try:
            html = fetch(page_url, delay_range=delay_range)
        except requests.exceptions.HTTPError:
            print(f"    page {page_num}: HTTP error (genuine end), stopping")
            break
        except Exception as e:
            print(f"    page {page_num}: gave up after retries ({e}) — "
                  f"marking area INCOMPLETE, will retry on next run")
            complete = False
            break

        tree = lxml_html.fromstring(html)
        links = extract_ads_from_page(tree)  # specific container, falls back to whole-page scan
        new_links = [l for l in links if l["listing_id"] not in seen_ids]

        if not new_links:
            consecutive_empty += 1
            if consecutive_empty >= 2:
                print(f"    page {page_num}: 2 consecutive pages with no new ads, stopping (last page reached)")
                break
            polite_sleep(delay_range)
            continue
        else:
            consecutive_empty = 0

        seen_ids.update(l["listing_id"] for l in new_links)
        all_links.extend(new_links)
        polite_sleep(delay_range)

    return all_links, complete


# ---------------------------------------------------------------------------
# INCREMENTAL SAVE / RESUME HELPERS
# ---------------------------------------------------------------------------

def load_progress(output_csv, progress_file):
    seen_listing_ids = set()
    done_area_ids = set()
    try:
        with open(output_csv, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                seen_listing_ids.add(row["listing_id"])
    except FileNotFoundError:
        pass
    try:
        with open(progress_file, "r", encoding="utf-8") as f:
            done_area_ids = set(line.strip() for line in f if line.strip())
    except FileNotFoundError:
        pass
    return seen_listing_ids, done_area_ids


def _file_has_content(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return bool(f.readline())
    except FileNotFoundError:
        return False


def save_leaf_results(writer, csv_file, progress_file, leaf, links, city, category, seen_listing_ids, mark_done=True):
    rows_written = 0
    with _csv_lock:
        for l in links:
            if l["listing_id"] in seen_listing_ids:
                continue
            seen_listing_ids.add(l["listing_id"])
            writer.writerow({
                "listing_id": l["listing_id"],
                "area_id": l["area_id"],
                "url": l["url"],
                "area_name": leaf["name"],
                "city": city,
                "category": category,
                "found_at": datetime.now(timezone.utc).isoformat(),
            })
            rows_written += 1
        csv_file.flush()

    if mark_done:
        with _progress_lock:
            with open(progress_file, "a", encoding="utf-8") as pf:
                pf.write(leaf["area_id"] + "\n")

    return rows_written


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------

def run(city="Lahore", city_id=1, category="Homes", output_csv=None,
        workers=10, delay_range=DEFAULT_DELAY_RANGE):
    output_csv = output_csv or f"zameen_links_{city.lower()}_{category.lower()}.csv"
    progress_file = output_csv + ".done_areas.txt"

    seen_listing_ids, done_area_ids = load_progress(output_csv, progress_file)
    if seen_listing_ids:
        print(f"[resume] {len(seen_listing_ids)} links already saved, "
              f"{len(done_area_ids)} areas already done — skipping those")

    root_url = f"{BASE_URL}/{category}/{city}-{city_id}-1.html"
    print(f"=== Starting from: {root_url} ===")
    _crawl_stats["branches"] = 0
    _crawl_stats["leaves"] = 0
    _crawl_stats["areas_visited"] = 0
    root_html = fetch(root_url, delay_range=delay_range)

    root_kind, root_items = classify_page(root_html)

    visited_ids = set()
    leaf_areas = []

    if root_kind == "branch":
        print(f"[{city}] {len(root_items)} top-level areas found. Building full area tree...")
        for area in root_items:
            crawl_area_tree(area, visited_ids, leaf_areas, delay_range)
    elif root_kind == "leaf":
        # Small city: no area breakdown at all — the whole city IS one leaf.
        print(f"[{city}] no area breakdown found — treating whole city as a single leaf area")
        leaf_areas.append({"area_id": f"{city}-root", "name": city, "url": root_url})
    else:
        print(f"[{city}] WARNING: nothing found on the root page at all "
              f"(neither areas nor ads) — check this city's URL/structure manually")

    todo_leaves = [leaf for leaf in leaf_areas if leaf["area_id"] not in done_area_ids]
    print(f"[{city}] {len(leaf_areas)} leaf areas total, {len(todo_leaves)} left to scrape. "
          f"Running with {workers} parallel workers...")

    file_is_new = not _file_has_content(output_csv)
    csv_file = open(output_csv, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
    if file_is_new:
        writer.writeheader()
        csv_file.flush()

    total_new_links = 0
    incomplete_count = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(collect_links_from_leaf, leaf["url"], delay_range): leaf
                for leaf in todo_leaves
            }
            for future in as_completed(futures):
                leaf = futures[future]
                try:
                    links, complete = future.result()
                except Exception as e:
                    print(f"  [failed] {leaf['name']}: {e} — will retry on next run")
                    continue

                rows_written = save_leaf_results(
                    writer, csv_file, progress_file, leaf, links, city, category,
                    seen_listing_ids, mark_done=complete
                )
                total_new_links += rows_written
                if not complete:
                    incomplete_count += 1
                status = "" if complete else " [INCOMPLETE - will retry next run]"
                print(f"  [done] {leaf['name']}: +{rows_written} links (total saved: {len(seen_listing_ids)}){status}")
    finally:
        csv_file.close()

    print(f"\n[{city}] RUN COMPLETE — {total_new_links} new links this run. "
          f"Total in file: {len(seen_listing_ids)}. "
          f"{incomplete_count} areas incomplete (will retry on next run). "
          f"File: {output_csv}")
    return output_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", default="Lahore")
    parser.add_argument("--city_id", type=int, default=1)
    parser.add_argument("--category", default="Homes")
    parser.add_argument("--workers", type=int, default=10)
    args, _unknown = parser.parse_known_args()
    run(city=args.city, city_id=args.city_id, category=args.category, workers=args.workers)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# MULTI-CITY: run the same scraper for several cities, one after another
# ---------------------------------------------------------------------------

CITIES = {
    "Lahore": 1,
    "Islamabad": 3,
    "Rawalpindi": 41,
    "Faisalabad": 16,
    "Multan": 15,
    "Peshawar": 17,
    "Gujranwala": 327,
    "Sialkot": 480,
    "Hyderabad": 30,
    "Quetta": 18,
}


def run_all(cities=None, category="Homes", workers=10):
    cities = cities or CITIES
    for city_name, city_id in cities.items():
        print(f"\n\n========== STARTING {city_name} ==========")
        try:
            run(city=city_name, city_id=city_id, category=category, workers=workers)
        except Exception as e:
            print(f"[ERROR] {city_name} failed: {e} — will need a re-run to retry this city")
            continue
    print("\n\n========== ALL CITIES DONE ==========")