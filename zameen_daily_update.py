"""
Zameen.com — Daily / Weekly Update Script
--------------------------------------------
Instead of re-scraping everything from scratch, this script:

  1. For each city, reuses the area tree (cached after the first run) —
     no need to rediscover branch/leaf structure every time.
  2. For each leaf area, checks ONLY the first few pages (default 3) —
     since Zameen sorts newest-first, new ads always appear near the top.
  3. Compares found listing_ids against what's already in
     zameen_links_{city}_homes.csv — only genuinely NEW ones get appended.
  4. Re-runs Step 2 (detail scraper) on each city's links file — it already
     skips listings it has scraped before, so this only processes the new ones.
  5. Re-runs the trend history fetcher (only fetches new/missing trend series).
  6. Rebuilds zameen_master.xlsx with the fresh data.

This is MUCH faster than a full re-scrape because step 2 only checks a
handful of pages per area instead of paginating through everything.

Install first (same as before):
    pip install requests beautifulsoup4 lxml pandas openpyxl numpy

Run in Jupyter:
    from zameen_daily_update import run_daily_update
    run_daily_update()

Or schedule it (see notes at the bottom of this file) to run automatically
every day/week via Windows Task Scheduler.
"""

import os
import csv
import json
import threading
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from lxml import html as lxml_html

from zameen_full_scraper import (
    fetch, classify_page, crawl_area_tree, _extract_ad_links,
    extract_ads_from_page, polite_sleep, _extract_area_links,
    ROOT_AREAS_XPATH, SUB_AREAS_XPATH,
    BASE_URL, DEFAULT_DELAY_RANGE,
)
from zameen_step2_scrape_details import run as scrape_details
from zameen_fetch_trend_history import run as fetch_trend_history
from zameen_build_master import build_master

# Same cities you've already scraped — edit this list as needed
CITIES = {
    "Lahore": 1,
    "Karachi": 2,
    "Islamabad": 3,
    "Faisalabad": 16,
    "Multan": 15,
    "Peshawar": 17,
    "Quetta": 18,
    "Sialkot": 480,   # was 479 by mistake: 479 is Lahore's Abbot Road area, not Sialkot
    # New cities (IDs verified Dec 2026). Not in CITIES so the weekly run stays on the
    # 8 cities; to scrape these, call the pipeline with cities=NEW_CITIES.
}
NEW_CITIES = {"Rawalpindi": 41, "Gujranwala": 327, "Hyderabad": 30}

CATEGORY = "Homes"
LINKS_FIELDNAMES = ["listing_id", "area_id", "url", "area_name", "city", "category", "found_at"]


# ---------------------------------------------------------------------------
# AREA TREE CACHING — build once, reuse every day
# ---------------------------------------------------------------------------
def get_or_build_leaf_areas(city, city_id, category=CATEGORY, force_rebuild=False):
    cache_file = f"zameen_leaf_areas_{city.lower()}.json"

    if not force_rebuild and os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    print(f"[{city}] building area tree (first time / forced rebuild)...")
    root_url = f"{BASE_URL}/{category}/{city}-{city_id}-1.html"
    root_html = fetch(root_url, delay_range=DEFAULT_DELAY_RANGE)
    kind, items = classify_page(root_html)

    visited_ids = set()
    leaf_areas = []
    if kind == "branch":
        for area in items:
            crawl_area_tree(area, visited_ids, leaf_areas, DEFAULT_DELAY_RANGE)
    elif kind == "leaf":
        leaf_areas.append({"area_id": f"{city}-root", "name": city, "url": root_url})

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(leaf_areas, f)
    print(f"[{city}] area tree cached — {len(leaf_areas)} leaf areas -> {cache_file}")
    return leaf_areas


# ---------------------------------------------------------------------------
# QUICK CHECK — only the first few pages of each leaf area
# ---------------------------------------------------------------------------
def quick_check_leaf(area_url, pages_to_check, delay_range=DEFAULT_DELAY_RANGE):
    all_links = []
    prefix = area_url.rsplit("-1.html", 1)[0]
    for page_num in range(1, pages_to_check + 1):
        # sort=date_desc forces newest-first ordering — without this, Zameen
        # defaults to "Popular" sort, so genuinely new listings may never
        # appear in the first few pages we check, and this daily-update
        # would keep missing them week after week.
        page_url = f"{prefix}-{page_num}.html?sort=date_desc"
        try:
            html = fetch(page_url, delay_range=delay_range)
        except Exception:
            break
        tree = lxml_html.fromstring(html)
        links = _extract_ad_links(tree)
        if not links:
            break
        all_links.extend(links)
    return all_links


def load_existing_listing_ids(links_file):
    if not os.path.exists(links_file):
        return set()
    df = pd.read_csv(links_file, dtype=str)
    return set(df["listing_id"])


def scan_city_newest(city, city_id, existing_ids, category=CATEGORY,
                     max_pages=400, patience=3, start_page=1, delay_range=DEFAULT_DELAY_RANGE):
    """
    Walks the CITY-LEVEL listing pages newest-first
    (/Homes/{City}-{id}-{page}.html?sort=date_desc) and stops once `patience`
    consecutive pages contain nothing we don't already have.

    Why not per-area: the cached area tree for several cities collapsed into a
    single "city root" leaf, so the old 3-pages-per-area check only ever looked
    at ~75 ads per city and missed almost every new listing. Scanning the whole
    city newest-first needs no area tree and cannot miss anything newer than
    the last listing we already know (patience tolerates promoted old ads that
    sit near the top).
    """
    prefix = f"{BASE_URL}/{category}/{city}-{city_id}"
    found = {}
    quiet = 0
    fails = 0
    pages = 0
    for page_num in range(start_page, max_pages + 1):
        url = f"{prefix}-{page_num}.html?sort=date_desc"
        try:
            html = fetch(url, delay_range=delay_range)
            fails = 0
        except Exception as e:
            # A 404 on a page past the last one just means "end of results".
            if getattr(getattr(e, "response", None), "status_code", None) == 404:
                break
            fails += 1
            print(f"  [{city}] page {page_num} failed: {e}")
            if fails >= 3:
                print(f"  [{city}] 3 pages failed in a row - stopping early (re-run later to catch the rest)")
                break
            continue
        pages += 1
        links = extract_ads_from_page(lxml_html.fromstring(html))
        if not links:
            break
        fresh = [l for l in links if l["listing_id"] not in existing_ids and l["listing_id"] not in found]
        for l in fresh:
            found[l["listing_id"]] = l
        quiet = 0 if fresh else quiet + 1
        if quiet >= patience:
            break
        polite_sleep(delay_range)
    else:
        print(f"  [{city}] hit max_pages={max_pages} - there may be even more new listings; run again")
    print(f"[{city}] scanned {pages} pages, {len(found)} new listings found")
    return list(found.values())


def get_top_areas(city, city_id, category=CATEGORY, delay_range=DEFAULT_DELAY_RANGE):
    """Top-level areas listed on the city page (e.g. DHA Defence, Gulshan-e-Iqbal...)."""
    root_url = f"{BASE_URL}/{category}/{city}-{city_id}-1.html"
    tree = lxml_html.fromstring(fetch(root_url, delay_range=delay_range))
    areas = []
    for xp in (ROOT_AREAS_XPATH, SUB_AREAS_XPATH):
        nodes = tree.xpath(xp)
        if nodes:
            areas = _extract_area_links(nodes[0])
        if areas:
            break
    if not areas:
        areas = _extract_area_links(tree)  # last resort: any area-looking link on the page
    return areas


def scan_area_newest(area, existing_ids, max_pages=400, patience=3, delay_range=DEFAULT_DELAY_RANGE):
    """Newest-first walk of ONE area's pages (each area has its own 400-page / 10,000-ad cap)."""
    prefix = area["url"].rsplit("-1.html", 1)[0]
    found = {}
    quiet = fails = 0
    hit_cap = True
    for page_num in range(1, max_pages + 1):
        try:
            html = fetch(f"{prefix}-{page_num}.html?sort=date_desc", delay_range=delay_range)
            fails = 0
        except Exception as e:
            if getattr(getattr(e, "response", None), "status_code", None) == 404:
                hit_cap = False
                break
            fails += 1
            if fails >= 3:
                print(f"  [{area['name']}] 3 pages failed in a row at page {page_num} ({e}) - stopping this area")
                hit_cap = False
                break
            continue
        links = extract_ads_from_page(lxml_html.fromstring(html))
        if not links:
            hit_cap = False
            break
        fresh = [l for l in links if l["listing_id"] not in existing_ids and l["listing_id"] not in found]
        for l in fresh:
            l["area_name"] = area["name"]
            found[l["listing_id"]] = l
        quiet = 0 if fresh else quiet + 1
        if quiet >= patience:
            hit_cap = False
            break
        polite_sleep(delay_range)
    if hit_cap:
        print(f"  [{area['name']}] hit {max_pages}-page cap - this area has even more ads than one search shows")
    return list(found.values())


def scan_city_by_areas(city, city_id, existing_ids, category=CATEGORY, max_pages=400,
                       patience=3, workers=6):
    """
    Deep scan: walk every top-level area of the city separately (in parallel).
    Zameen shows at most 400 pages (10,000 ads) per search, so the whole-city
    listing can never reach beyond the newest 10,000; each area has its own cap.
    """
    areas = get_top_areas(city, city_id, category)
    print(f"[{city}] {len(areas)} top-level areas found - scanning each one...")
    found = {}
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(scan_area_newest, a, existing_ids, max_pages, patience): a for a in areas}
        for fut in as_completed(futures):
            a = futures[fut]
            try:
                links = fut.result()
            except Exception as e:
                print(f"  [error] {a['name']}: {e}")
                continue
            with lock:
                for l in links:
                    found.setdefault(l["listing_id"], l)
            print(f"  [{city}] {a['name']}: +{len(links)} (running total {len(found)})")
    print(f"[{city}] area scan done - {len(found)} new listings found")
    return list(found.values())


def daily_update_city(city, city_id, category=CATEGORY, max_pages=400, workers=10,
                      patience=3, start_page=1, by_area=False, **_ignored):
    links_file = f"zameen_links_{city.lower()}_{category.lower()}.csv"
    existing_ids = load_existing_listing_ids(links_file)
    print(f"[{city}] {len(existing_ids)} listings already known")

    if by_area:
        links = scan_city_by_areas(city, city_id, existing_ids, category,
                                   max_pages=max_pages, patience=patience, workers=workers)
    else:
        links = scan_city_newest(city, city_id, existing_ids, category, max_pages=max_pages,
                                 patience=patience, start_page=start_page)
    now = datetime.now(timezone.utc).isoformat()
    new_rows = [{
        "listing_id": l["listing_id"], "area_id": l["area_id"], "url": l["url"],
        "area_name": l.get("area_name") or f"area_{l['area_id']}", "city": city, "category": category,
        "found_at": now,
    } for l in links]

    if new_rows:
        file_is_new = not os.path.exists(links_file)
        with open(links_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LINKS_FIELDNAMES)
            if file_is_new:
                writer.writeheader()
            writer.writerows(new_rows)

    print(f"[{city}] {len(new_rows)} NEW listings found and added")
    return len(new_rows)


# ---------------------------------------------------------------------------
# FULL PIPELINE
# ---------------------------------------------------------------------------
def run_daily_update(cities=None, max_pages=400, workers=10, patience=3, start_page=1, by_area=False, rebuild_trends=True, rebuild_master_file=True, live_check=False):
    cities = cities or CITIES

    print("=" * 60)
    print("STEP 1: Checking each city for new listings")
    print("=" * 60)
    total_new = 0
    for city_name, city_id in cities.items():
        print(f"\n--- {city_name} ---")
        try:
            total_new += daily_update_city(city_name, city_id, max_pages=max_pages, workers=workers,
                                            patience=patience, start_page=start_page,
                                            by_area=by_area)
        except Exception as e:
            print(f"[ERROR] {city_name} failed: {e}")

    print(f"\nTotal new listings found across all cities: {total_new}")

    print("\n" + "=" * 60)
    print("STEP 2: Scraping details for new listings only")
    print("=" * 60)
    for city_name in cities:
        input_file = f"zameen_links_{city_name.lower()}_{CATEGORY.lower()}.csv"
        if os.path.exists(input_file):
            print(f"\n--- {city_name} ---")
            scrape_details(input_csv=input_file, workers=workers)

    if live_check:
        from zameen_live_check import run_live_check
        run_live_check(cities=list(cities), workers=6)

    if rebuild_trends:
        print("\n" + "=" * 60)
        print("STEP 3: Updating price trend history")
        print("=" * 60)
        fetch_trend_history(workers=workers)

    if rebuild_master_file:
        print("\n" + "=" * 60)
        print("STEP 4: Rebuilding master file")
        print("=" * 60)
        build_master()

    print("\n" + "=" * 60)
    print(f"DAILY UPDATE COMPLETE — {total_new} new listings added")
    print("=" * 60)


if __name__ == "__main__":
    run_daily_update()


# ---------------------------------------------------------------------------
# SCHEDULING (run this automatically every day/week)
# ---------------------------------------------------------------------------
# Windows Task Scheduler:
#   1. Search "Task Scheduler" in Start Menu -> Create Basic Task
#   2. Name it "Zameen Daily Update", set trigger to Daily (or Weekly)
#   3. Action: "Start a program"
#      Program/script:  C:\Users\DEV\AppData\Local\Programs\Python\Python312\python.exe
#      Add arguments:   zameen_daily_update.py
#      Start in:        C:\Users\DEV\Desktop\Zameen   (your project folder)
#   4. Finish. It will now run automatically at the scheduled time, even if
#      you're not logged into Jupyter — as long as the PC is on.
# ---------------------------------------------------------------------------