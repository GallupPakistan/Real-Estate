"""
Zameen.com Scraper — STEP 2: Detail + Price Trend Scraper
----------------------------------------------------------------
Reads the links CSV produced by Step 1, then for every listing:

  1. Opens the ad's detail page and extracts:
     title, price, type, purpose, bedrooms, bathrooms, area/size,
     added date, description, amenities (raw text), agency name, agent name

  2. Calls the price-trend API:
     https://www.zameen.com/api/listing/areaTrends?listingExternalID={id}
     and extracts: land_group, avg_price, avg_price_per_sqft,
     change_percentage (overall/6mo/1yr/2yr), and location breadcrumb.
     NOTE: not every listing has trend data (smaller/newer societies may not).
     When missing, those columns are just left blank — this does NOT stop
     the script.

Runs multiple listings IN PARALLEL (threaded), saves incrementally (crash-safe),
and resumes automatically if interrupted — same approach as Step 1.

Install first:
    pip install requests beautifulsoup4

Run in Jupyter:
    from zameen_step2_scrape_details import run
    run(input_csv="zameen_links_karachi_homes.csv", workers=10)

Output:
    zameen_details_karachi_homes.csv
"""

import re
import csv
import json
import time
import random
import argparse
import threading
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from bs4 import BeautifulSoup
import pandas as pd

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

DEFAULT_DELAY_RANGE = (0.3, 0.8)

from zameen_http import Session  # curl_cffi (Chrome fingerprint) - needed since Cloudflare blocks plain requests
_session = Session()

_csv_lock = threading.Lock()
_progress_lock = threading.Lock()

FIELDNAMES = [
    "listing_id", "url", "status",
    "title", "type", "purpose", "price_raw",
    "bedrooms", "bathrooms", "area_raw",
    "added_raw", "location_raw",
    "description", "amenities_raw",
    "agency_name", "agent_name",
    # from price-trend API:
    "trend_available", "trend_id", "land_group",
    "trend_avg_price", "trend_avg_price_per_sqft",
    "trend_change_pct_overall",
    "trend_change_pct_6mo", "trend_change_pct_1yr", "trend_change_pct_2yr",
    "breadcrumb_city", "breadcrumb_area", "breadcrumb_subarea", "breadcrumb_project",
    "scraped_at",
]


def polite_sleep(delay_range):
    time.sleep(random.uniform(*delay_range))


def fetch(url, max_retries=5, delay_range=DEFAULT_DELAY_RANGE, as_json=False):
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = _session.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            return resp.json() if as_json else resp.text
        except requests.exceptions.HTTPError:
            raise
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError,
                json.JSONDecodeError) as e:
            last_error = e
            wait = min(20, 1.5 ** attempt) + random.uniform(0, 1)
            time.sleep(wait)
    raise last_error


# ---------------------------------------------------------------------------
# DETAIL PAGE PARSING
# ---------------------------------------------------------------------------

def parse_detail_page(html):
    soup = BeautifulSoup(html, "html.parser")

    # Title: from the <title> tag, strip Zameen's suffix
    title = None
    if soup.title:
        title = soup.title.get_text(strip=True)
        title = re.sub(r"\s*-\s*Zameen\.com.*$", "", title)
        title = re.sub(r"\s*ID\d+\s*$", "", title).strip()

    text_blob = soup.get_text(separator="|", strip=True)

    # REAL structure confirmed from live pages: label and value are SEPARATE
    # pipe-delimited tokens, e.g. "...Details|Type|House|Price|PKR|1.25 Crore|
    # Bath(s)|3|Area|120 Sq. Yd.|Purpose|For Sale|Bedroom(s)|2|Added|5 days
    # ago|Location|Malir, Karachi, Sindh|Description|..."
    # (NOT concatenated like "TypeHouse" as earlier assumed.)

    # ---- Two page layouts exist: OLD (|Type|House|Price|PKR|..) and the NEW one
    # Zameen rolled out in late 2026 (|Property Type|House|..|Bedrooms|3 Beds|..).
    # Try the new layout first, then fall back to the old one.
    def _first(*patterns, flags=0):
        for pat in patterns:
            m = re.search(pat, text_blob, flags)
            if m:
                return m.group(1).strip()
        return None

    ptype = _first(r"\|Property Type\|([^\|]+)\|", r"\|Type\|([^\|]+)\|")

    price_core = _first(r"\|Property price\|PKR\|([^\|]+)\|", r"\|Price\|PKR\|([^\|]+)\|",
                        r"\|PKR\|([^\|]+)\|[^\|]+\|Home Loan\|")
    price_raw = f"PKR {price_core}" if price_core else None

    bathrooms = _first(r"\|Bathrooms\|(\d+)\s*Baths?\|", r"\|Bath\(s\)\|(\d+)\|")
    bedrooms = _first(r"\|Bedrooms\|(\d+)\s*Beds?\|", r"\|Bedroom\(s\)\|(\d+)\|")
    area_raw = _first(r"\|Area\|([^\|]+)\|")
    purpose = _first(r"\|Purpose\|([^\|]+)\|")

    # Added: new layout gives an absolute date ("Posted On|29 November 2026").
    # Convert to the same relative style as before ("5 days ago") so the
    # dashboard's freshness logic keeps working.
    added_raw = _first(r"\|Added\|([^\|]+)\|")
    if not added_raw:
        posted = _first(r"\|Posted On\|([^\|]+)\|")
        if posted:
            try:
                from datetime import datetime as _dt
                days = (_dt.now().date() - _dt.strptime(posted, "%d %B %Y").date()).days
                days = max(days, 0)
                added_raw = "today" if days == 0 else ("1 day ago" if days == 1 else f"{days} days ago")
            except Exception:
                added_raw = posted

    # Location: new layout = the line right after the price in the page header
    location_raw = _first(r"\|Location\|([^\|]+)\|Description\|",
                          r"\|PKR\|[^\|]+\|([^\|]+)\|Home Loan\|")

    description = _first(r"\|Property ID\|\d+\|Description\|(.*?)\|Show More\|",
                         r"\|Description\|(.*?)\|Amenities\|", flags=re.S)
    if description:
        description = description.replace("|", " ").strip()

    amenities_raw = _first(r"\|Show More\|Amenities\|(.*?)\|Nearby Locations and Other Facilities\|",
                           r"\|Show More\|Amenities\|(.*?)\|Location and Nearby Places\|",
                           r"\|Amenities\|(.*?)\|Location\s*&\s*Nearby", flags=re.S)
    if amenities_raw:
        amenities_raw = amenities_raw.replace("|", "; ").strip()

    # Agency / agent. New layout: "View Agency|TE|Agency Name|Agent:|Person|"
    agency_name = None
    ag = re.search(r"\|View Agency\|(.*?)\|Agent:\|", text_blob)
    if ag:
        parts = [t for t in ag.group(1).split("|") if t.strip()]
        if parts:
            agency_name = parts[-1].strip()
    if not agency_name:
        agency_link = soup.find("a", href=re.compile(r"/Profile/"))
        if agency_link:
            t = agency_link.get_text(strip=True)
            agency_name = t if t and t != "View Agency" else None

    agent_name = _first(r"\|Agent\|:\|([^\|]+)\|", r"\|Agent:\|([^\|]+)\|")

    result = {
        "title": title,
        "type": ptype,
        "purpose": purpose,
        "price_raw": price_raw,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "area_raw": area_raw,
        "added_raw": added_raw,
        "location_raw": location_raw,
        "description": description,
        "amenities_raw": amenities_raw,
        "agency_name": agency_name,
        "agent_name": agent_name,
    }

    if not any([ptype, price_raw, bedrooms, bathrooms]):
        _save_debug_sample(text_blob)

    return result


_debug_sample_count = 0
_debug_lock = threading.Lock()


def _save_debug_sample(text_blob, max_samples=3):
    global _debug_sample_count
    with _debug_lock:
        if _debug_sample_count >= max_samples:
            return
        _debug_sample_count += 1
        fname = f"debug_failed_sample_{_debug_sample_count}.txt"
        try:
            with open(fname, "w", encoding="utf-8") as f:
                f.write(text_blob)
            print(f"    [debug] core fields still missing — saved raw text to {fname}")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# PRICE TREND API
# ---------------------------------------------------------------------------

_TREND_API_BLOCKED = False


def fetch_price_trend(listing_id, delay_range=DEFAULT_DELAY_RANGE):
    global _TREND_API_BLOCKED
    # Since Dec 2026 Zameen puts this API behind a JavaScript bot-check (HTTP 503
    # "Security check"). Once we see that, stop calling it for the rest of the run
    # (area/trend info is then inferred from the location in build_master).
    if _TREND_API_BLOCKED:
        return _empty_trend()
    url = f"https://www.zameen.com/api/listing/areaTrends?listingExternalID={listing_id}"
    try:
        data = fetch(url, delay_range=delay_range, as_json=True)
    except Exception as e:
        resp = getattr(e, "response", None)
        if getattr(resp, "status_code", None) == 503:
            _TREND_API_BLOCKED = True
            print("    [trend API blocked by Zameen security check - skipping trend API for this run]")
        return _empty_trend()

    if not data or not data.get("success") or "index" not in data:
        return _empty_trend()

    idx = data["index"]
    if not idx:  # API can return "index": null when no trend data exists
        return _empty_trend()

    cp = idx.get("change_percentage_by_price") or {}
    loc = idx.get("location") or {}
    breadcrumb = loc.get("breadcrumb") or []

    six_mo = cp.get("six_months_ago") or {}
    one_yr = cp.get("one_year_ago") or {}
    two_yr = cp.get("two_year_ago") or {}

    # breadcrumb levels: 1=country,2=province/state,3=city,4=area,5=subarea,6=project
    bmap = {}
    for b in breadcrumb:
        if not b:
            continue
        bmap[b.get("level")] = (b.get("title") or {}).get("en")

    return {
        "trend_available": True,
        "trend_id": idx.get("id"),
        "land_group": idx.get("land_group"),
        "trend_avg_price": idx.get("avg_price"),
        "trend_avg_price_per_sqft": idx.get("avg_price_per_sqft"),
        "trend_change_pct_overall": idx.get("change_percentage"),
        "trend_change_pct_6mo": six_mo.get("change_percentage"),
        "trend_change_pct_1yr": one_yr.get("change_percentage"),
        "trend_change_pct_2yr": two_yr.get("change_percentage"),
        "breadcrumb_city": bmap.get(3),
        "breadcrumb_area": bmap.get(4),
        "breadcrumb_subarea": bmap.get(5),
        "breadcrumb_project": bmap.get(6),
    }


def _empty_trend():
    return {
        "trend_available": False,
        "trend_id": None,
        "land_group": None,
        "trend_avg_price": None,
        "trend_avg_price_per_sqft": None,
        "trend_change_pct_overall": None,
        "trend_change_pct_6mo": None,
        "trend_change_pct_1yr": None,
        "trend_change_pct_2yr": None,
        "breadcrumb_city": None,
        "breadcrumb_area": None,
        "breadcrumb_subarea": None,
        "breadcrumb_project": None,
    }


# ---------------------------------------------------------------------------
# ONE LISTING = detail page + trend, combined
# ---------------------------------------------------------------------------

def recover_real_url(url):
    """
    Some links in the CSV are Facebook/Twitter share-button URLs that embed
    the real Zameen property URL as a query parameter, e.g.:
        https://www.facebook.com/sharer/sharer.php?u=https://www.zameen.com/Property/...html
    Extract and return the real URL if found, so we don't lose that listing's data.
    """
    marker = "https://www.zameen.com/Property/"
    if not url.startswith(marker) and marker in url:
        idx = url.find(marker)
        return url[idx:]
    return url


def scrape_one_listing(listing_id, url, delay_range=DEFAULT_DELAY_RANGE):
    url = recover_real_url(url)

    # If, even after recovery, this still isn't a real Zameen property URL,
    # it's genuinely unusable — mark it permanently instead of retrying forever.
    if "zameen.com/Property/" not in url:
        row = {k: None for k in FIELDNAMES}
        row.update({
            "listing_id": listing_id,
            "url": url,
            "status": "invalid_url",
            "scraped_at": datetime.now(timezone.utc).isoformat(),
        })
        return row

    try:
        html = fetch(url, delay_range=delay_range)
    except requests.exceptions.HTTPError as e:
        status_code = getattr(e.response, "status_code", None)
        if status_code in (404, 410):
            # Listing was removed/expired on Zameen — this is a normal,
            # permanent outcome (not a bug), so we save a "removed" row
            # instead of letting it fail and get retried forever.
            row = {k: None for k in FIELDNAMES}
            row.update({
                "listing_id": listing_id,
                "url": url,
                "status": "removed",
                "scraped_at": datetime.now(timezone.utc).isoformat(),
            })
            return row
        raise  # any other HTTP error -> treat as a real failure, retry next run

    details = parse_detail_page(html)
    trend = fetch_price_trend(listing_id, delay_range=delay_range)

    row = {
        "listing_id": listing_id,
        "url": url,
        "status": "ok",
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }
    row.update(details)
    row.update(trend)
    return row


# ---------------------------------------------------------------------------
# INCREMENTAL SAVE / RESUME HELPERS
# ---------------------------------------------------------------------------

def _file_has_content(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return bool(f.readline())
    except FileNotFoundError:
        return False


def load_done_ids(output_csv):
    done = set()
    try:
        with open(output_csv, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add(row["listing_id"])
    except FileNotFoundError:
        pass
    except csv.Error as e:
        print(f"  [warning] {output_csv} has a malformed row ({e}) — "
              f"falling back to pandas with bad-line skipping")
        try:
            df = pd.read_csv(output_csv, dtype=str, on_bad_lines="warn", engine="python")
            done = set(df["listing_id"].dropna())
        except Exception as e2:
            print(f"  [error] still could not read {output_csv}: {e2}")
    return done


def read_input_links(input_csv):
    rows = []
    seen = set()
    try:
        with open(input_csv, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                lid = row["listing_id"]
                if lid in seen:
                    continue
                seen.add(lid)
                rows.append({"listing_id": lid, "url": row["url"]})
    except csv.Error as e:
        print(f"  [warning] {input_csv} has a malformed row ({e}) — "
              f"falling back to pandas with bad-line skipping")
        df = pd.read_csv(input_csv, dtype=str, on_bad_lines="warn", engine="python")
        for _, row in df.iterrows():
            lid = row.get("listing_id")
            if pd.isna(lid) or lid in seen:
                continue
            seen.add(lid)
            rows.append({"listing_id": lid, "url": row.get("url")})
    return rows


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------

def run(input_csv, output_csv=None, workers=10, delay_range=DEFAULT_DELAY_RANGE, limit=None):
    """
    limit: if set (e.g. limit=5), only scrapes the first N links from the
           input CSV — useful for a quick test before running the full file.
    """
    output_csv = output_csv or input_csv.replace("zameen_links_", "zameen_details_")
    if output_csv == input_csv:
        output_csv = "zameen_details_output.csv"

    all_links = read_input_links(input_csv)
    print(f"Loaded {len(all_links)} unique links from {input_csv}")

    if limit:
        all_links = all_links[:limit]
        print(f"[test mode] limiting to first {limit} links")

    done_ids = load_done_ids(output_csv)
    if done_ids:
        print(f"[resume] {len(done_ids)} listings already scraped — skipping those")

    todo = [l for l in all_links if l["listing_id"] not in done_ids]
    print(f"{len(todo)} listings left to scrape. Running with {workers} parallel workers...")

    file_is_new = not _file_has_content(output_csv)
    csv_file = open(output_csv, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
    if file_is_new:
        writer.writeheader()
        csv_file.flush()

    completed = 0
    failed = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(scrape_one_listing, l["listing_id"], l["url"], delay_range): l
                for l in todo
            }
            for future in as_completed(futures):
                link = futures[future]
                try:
                    row = future.result()
                except Exception as e:
                    print(f"  [failed] listing_id={link['listing_id']}: {e}")
                    failed += 1
                    continue

                with _csv_lock:
                    writer.writerow(row)
                    csv_file.flush()

                completed += 1
                if completed % 25 == 0:
                    print(f"  progress: {completed}/{len(todo)} scraped "
                          f"({failed} failed so far)")
    finally:
        csv_file.close()

    print(f"\nDONE this run — {completed} scraped, {failed} failed. "
          f"File: {output_csv}")
    return output_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="e.g. zameen_links_lahore_homes.csv")
    parser.add_argument("--output", required=False, default=None)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    args, _unknown = parser.parse_known_args()
    run(input_csv=args.input, output_csv=args.output, workers=args.workers, limit=args.limit)


if __name__ == "__main__":
    main()