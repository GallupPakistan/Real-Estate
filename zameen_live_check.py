"""
Zameen.com — LIVE ad check
--------------------------
Finds out which ads in our master file are STILL LIVE on Zameen right now.

How: walk every area of a city page by page and collect only the ad IDs
(no ad pages are opened, so this is much lighter than the detail scraper).
Anything we have in the master but did NOT see in this walk is old / sold /
removed. Result per city:

    zameen_live_ids_{city}.csv      listing_id, seen_at   (ads live right now)
    zameen_live_last_seen.csv       listing_id, last_seen (history, all scans)

zameen_build_master.py reads these files and adds two columns to the master:
    is_live     1 = seen in the latest live check, 0 = not seen (old/sold), blank = city not checked yet
    last_seen   date the ad was last seen live

Run (Jupyter):
    from zameen_live_check import run_live_check
    run_live_check(cities=["Sialkot"])        # small test first
    run_live_check()                          # all cities (30-60 min)
Then:
    from zameen_build_master import build_master
    build_master()

Safety: if any page of a city keeps failing (blocked / network), that city's
result is treated as INCOMPLETE and the old live file is left untouched, so a
bad run can never mark live ads as sold.
"""

import os
import re
import csv
import threading
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

from lxml import html as lxml_html

from zameen_full_scraper import (
    fetch, extract_ads_from_page, polite_sleep, _extract_area_links,
    ROOT_AREAS_XPATH, SUB_AREAS_XPATH, BASE_URL, DEFAULT_DELAY_RANGE,
)

CATEGORY = "Homes"
LAST_SEEN_FILE = "zameen_live_last_seen.csv"
MAX_PAGES = 400               # Zameen never shows more than 400 pages per search
EXTRA_SORTS = ("date_asc", "price_asc", "price_desc")   # used to reach past the cap


def live_file(city, category=CATEGORY):
    return f"zameen_live_ids_{city.lower()}.csv"


# ---------------------------------------------------------------------------
# low-level helpers (small on purpose, so they can be replaced in tests)
# ---------------------------------------------------------------------------
def _get_page_ids(url, delay_range=DEFAULT_DELAY_RANGE):
    """Returns the list of listing_ids on one search-result page.
    Returns None when the page does not exist (404 = end of results).
    Raises on any other failure."""
    try:
        html = fetch(url, delay_range=delay_range)
    except Exception as e:
        if getattr(getattr(e, "response", None), "status_code", None) == 404:
            return None
        raise
    return [l["listing_id"] for l in extract_ads_from_page(lxml_html.fromstring(html))]


_TOTAL_RES = (re.compile(r"of\s+([\d,]+)\s+Homes", re.I),
              re.compile(r"([\d,]+)\s+(?:Properties|Homes)\s+for\s+Sale", re.I))


def _get_expected_total(url, delay_range=DEFAULT_DELAY_RANGE):
    """The ad count Zameen itself prints on page 1 of a search ('1 to 25 of 26,443 Homes').
    Returns None if it cannot be read (then no sanity check is done)."""
    try:
        text = fetch(url, delay_range=delay_range)
    except Exception:
        return None
    for rx in _TOTAL_RES:
        m = rx.search(text)
        if m:
            try:
                return int(m.group(1).replace(",", ""))
            except ValueError:
                pass
    return None


def _get_child_areas(area_url, delay_range=DEFAULT_DELAY_RANGE):
    tree = lxml_html.fromstring(fetch(area_url, delay_range=delay_range))
    for xp in (SUB_AREAS_XPATH, ROOT_AREAS_XPATH):
        nodes = tree.xpath(xp)
        if nodes:
            areas = _extract_area_links(nodes[0])
            if areas:
                return areas
    return []


def _top_areas(city, city_id, category=CATEGORY):
    return _get_child_areas(f"{BASE_URL}/{category}/{city}-{city_id}-1.html")


def _greedy_areas(city, city_id, category=CATEGORY):
    """Last resort used by the daily-update deep scan too: any area-looking link on the city page."""
    tree = lxml_html.fromstring(fetch(f"{BASE_URL}/{category}/{city}-{city_id}-1.html",
                                      delay_range=DEFAULT_DELAY_RANGE))
    return _extract_area_links(tree)


def _walk(prefix, sort=None, max_pages=MAX_PAGES, delay_range=DEFAULT_DELAY_RANGE, sleep=True):
    """Walks pages 1..max_pages of one search. Returns (ids, hit_cap, ok)."""
    ids = set()
    fails = 0
    for page in range(1, max_pages + 1):
        url = f"{prefix}-{page}.html" + (f"?sort={sort}" if sort else "")
        try:
            got = _get_page_ids(url, delay_range)
            fails = 0
        except Exception:
            fails += 1
            if fails >= 3:
                return ids, False, False          # blocked / network trouble -> incomplete
            continue
        if not got:                                # 404 or empty page = end of results
            return ids, False, True
        ids.update(got)
        if sleep:
            polite_sleep(delay_range)
    return ids, True, True                         # reached the 400-page cap


def scan_area_live(area, depth=0, seen_urls=None, sleep=True):
    """All live ids of one area. If the area is bigger than one search can show
    (400 pages), go into its sub-areas; if it has none, union several sort orders.
    Returns (ids, ok)."""
    seen_urls = seen_urls if seen_urls is not None else set()
    prefix = area["url"].rsplit("-1.html", 1)[0]
    ids, capped, ok = _walk(prefix, sort="date_desc", sleep=sleep)
    if not capped:
        # Sanity check against the total Zameen prints on page 1: a block page or a
        # hiccup can look like "end of results" and silently cut the walk short.
        expected = _get_expected_total(f"{prefix}-1.html?sort=date_desc")
        if expected and len(ids) < 0.9 * expected:
            more, _, ok2 = _walk(prefix, sort="date_desc", sleep=sleep)   # one retry
            ids |= more
            ok = ok and ok2
            if len(ids) < 0.9 * expected:
                # Zameen sometimes counts ads it does not list on the pages (hidden/duplicate),
                # so a small shortfall in ONE area is only noted. The city-level check decides.
                print(f"    [{area['name']}] note: {len(ids)} listed vs {expected} counted by Zameen")
        return ids, ok
    if not ok:
        return ids, ok

    # Bigger than one search shows -> split further
    children = []
    if depth < 3:
        try:
            children = [c for c in _get_child_areas(area["url"])
                        if c["url"] != area["url"] and c["url"] not in seen_urls]
        except Exception:
            children = []
    if children:
        for c in children:
            seen_urls.add(c["url"])
        all_ok = True
        for c in children:
            cids, cok = scan_area_live(c, depth + 1, seen_urls, sleep)
            ids |= cids
            all_ok &= cok
        print(f"    [{area['name']}] >10,000 ads: split into {len(children)} sub-areas, {len(ids)} ids")
        return ids, ok and all_ok

    for s in EXTRA_SORTS:                         # no sub-areas: different orderings reach different ads
        more, _, ok2 = _walk(prefix, sort=s, sleep=sleep)
        ids |= more
        ok = ok and ok2
    print(f"    [{area['name']}] >10,000 ads and no sub-areas: used several sort orders, {len(ids)} ids "
          f"(may still be slightly short)")
    return ids, ok


# ---------------------------------------------------------------------------
# per city / all cities
# ---------------------------------------------------------------------------
def live_check_city(city, city_id, category=CATEGORY, workers=6):
    city_url = f"{BASE_URL}/{category}/{city}-{city_id}-1.html?sort=date_desc"
    expected_city = _get_expected_total(city_url)
    areas = _top_areas(city, city_id, category)
    if not areas and (expected_city is None or expected_city > 9000):
        # Big city whose area list is not in the usual place: use the same fallback as the
        # deep scan (by_area=True) - otherwise one search can only show the newest 10,000 ads.
        areas = _greedy_areas(city, city_id, category)
        if areas:
            print(f"[{city}] area list found with the fallback ({len(areas)} areas)")
    if not areas:
        # Small cities (e.g. Sialkot) have no area list on the city page: the city page itself
        # holds all the ads, so walk it directly.
        print(f"[{city}] no area list on the city page - walking the whole city listing instead")
        areas = [{"name": city, "url": f"{BASE_URL}/{category}/{city}-{city_id}-1.html"}]
    print(f"[{city}] checking {len(areas)} areas for live ads...")
    live, lock, all_ok = set(), threading.Lock(), True
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(scan_area_live, a): a for a in areas}
        for fut in as_completed(futs):
            a = futs[fut]
            try:
                ids, ok = fut.result()
            except Exception as e:
                print(f"  [error] {a['name']}: {e}")
                all_ok = False
                continue
            with lock:
                live |= ids
            if not ok:
                all_ok = False
                print(f"  [{city}] {a['name']}: INCOMPLETE ({len(ids)} ids so far)")
    if all_ok and expected_city and len(live) < 0.8 * expected_city:
        print(f"[{city}] found {len(live)} live ads but Zameen shows {expected_city} for the city "
              f"({100 * len(live) / expected_city:.0f}%) - too few, some areas are probably missing")
        all_ok = False
    print(f"[{city}] {len(live)} live ads found" + (f" (Zameen shows {expected_city})" if expected_city else "")
          + ("" if all_ok else "  - INCOMPLETE, old live file kept"))
    if not all_ok or not live:
        return None
    now = datetime.now(timezone.utc).isoformat()
    with open(live_file(city, category), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["listing_id", "seen_at"])
        w.writerows((i, now) for i in sorted(live))
    _update_last_seen(live)
    return len(live)


def _update_last_seen(ids, path=LAST_SEEN_FILE):
    today = datetime.now().strftime("%Y-%m-%d")
    seen = {}
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            r = csv.reader(f)
            next(r, None)
            seen = {row[0]: row[1] for row in r if len(row) >= 2}
    for i in ids:
        seen[str(i)] = today
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["listing_id", "last_seen"])
        w.writerows(seen.items())


def run_live_check(cities=None, workers=6, category=CATEGORY):
    from zameen_daily_update import CITIES            # imported here to avoid a circular import
    cities = cities or list(CITIES)
    if isinstance(cities, (list, tuple)):
        cities = {c: CITIES[c] for c in cities}
    print("=" * 60)
    print("LIVE CHECK: which ads are still on Zameen right now?")
    print("=" * 60)
    out = {}
    for city, cid in cities.items():
        print(f"\n--- {city} ---")
        try:
            out[city] = live_check_city(city, cid, category, workers)
        except Exception as e:
            print(f"[ERROR] {city} failed: {e}")
            out[city] = None
    print("\nSummary (live ads found; None = incomplete/skipped, old file kept):")
    for c, n in out.items():
        print(f"  {c}: {n}")
    print("Now run:  from zameen_build_master import build_master; build_master()")
    return out


if __name__ == "__main__":
    run_live_check()
