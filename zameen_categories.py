"""
Zameen.com - Plots / Commercial / Rentals collector
----------------------------------------------------
Reads everything straight from the SEARCH-RESULT cards (price, location,
property type, beds, baths, area, title, "Added x ago"), so no per-ad detail
page is needed. A full snapshot of a category+city is a few hundred requests.

Every run is a complete snapshot: every ad seen is LIVE. Ads we saw in an
earlier run but not in this one are kept and flagged is_live = 0 (sold/removed).

Categories (key -> URL folder):
    plots_sale, commercial_sale, rent_houses, rent_flats, rent_commercial

Output (one file per category, all cities together):
    zameen_cat_<category>.parquet

Use in Jupyter (after Restart kernel):
    from zameen_categories import run_categories
    run_categories(cities=["Hyderabad"])                 # quick test
    run_categories()                                      # everything
    run_categories(categories=["plots_sale"], cities=["Karachi", "Lahore"])
"""
import os
import re
import time
import random
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from lxml import html as lxml_html

from zameen_http import Session

BASE_URL = "https://www.zameen.com"

CATEGORIES = {
    "plots_sale":      {"path": "Plots",                    "purpose": "Sale", "group": "Plots"},
    "commercial_sale": {"path": "Commercial",               "purpose": "Sale", "group": "Commercial"},
    "rent_houses":     {"path": "Rentals_Houses_Property",  "purpose": "Rent", "group": "Houses"},
    "rent_flats":      {"path": "Rentals_Flats_Apartments", "purpose": "Rent", "group": "Flats"},
    "rent_commercial": {"path": "Rentals_Commercial",       "purpose": "Rent", "group": "Commercial"},
}

# Verified by hand on 8 Dec 2026 (page 1 of each category returned HTTP 200).
CITIES = {
    "Lahore": 1, "Karachi": 2, "Islamabad": 3, "Rawalpindi": 41, "Faisalabad": 16,
    "Multan": 15, "Peshawar": 17, "Quetta": 18, "Sialkot": 480,
    "Gujranwala": 327, "Hyderabad": 30,
}

MAX_PAGES = 400            # Zameen stops serving results after 400 pages (10,000 ads)
_session = Session()


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def _get(url, tries=6):
    """Returns html text, or None if the page does not exist (404 = end of results)."""
    for attempt in range(tries):
        try:
            time.sleep(random.uniform(0.15, 0.5))
            r = _session.get(url, timeout=30)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return r.text
            wait = min(60, 3 * (attempt + 1) ** 2)       # 503 / 429 etc: back off
        except Exception:
            wait = min(60, 3 * (attempt + 1))
        time.sleep(wait)
    raise RuntimeError(f"gave up after {tries} tries: {url}")


# ---------------------------------------------------------------------------
# PARSING
# ---------------------------------------------------------------------------
_PRICE_MULT = {"crore": 1e7, "lakh": 1e5, "lac": 1e5, "arab": 1e9, "thousand": 1e3, "million": 1e6}
_MARLA_SQFT = 272.25


def parse_price(txt):
    if not isinstance(txt, str) or not txt:
        return None
    t = txt.replace(",", "").strip().lower()
    m = re.search(r"([\d.]+)\s*([a-z]*)", t)
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    return v * _PRICE_MULT.get(m.group(2), 1.0)


def parse_area(txt):
    """-> (value, unit, sqft)"""
    if not isinstance(txt, str) or not txt:
        return None, None, None
    t = txt.replace(",", "").strip()
    m = re.search(r"([\d.]+)\s*(.*)", t)
    if not m:
        return None, None, None
    try:
        v = float(m.group(1))
    except ValueError:
        return None, None, None
    u = m.group(2).strip().lower()
    if u.startswith("sqft") or "sq. ft" in u or "sq ft" in u:
        return v, "Sq. Ft.", v
    if "sq. yd" in u or "sq yd" in u or u.startswith("sqyd"):
        return v, "Sq. Yd.", v * 9
    if "sq. m" in u or u.startswith("sqm"):
        return v, "Sq. M.", v * 10.7639
    if u.startswith("marla"):
        return v, "Marla", v * _MARLA_SQFT
    if u.startswith("kanal"):
        return v, "Kanal", v * 20 * _MARLA_SQFT
    return v, u or None, None


def parse_added(txt, now):
    """'Added 5 minutes ago' / 'Added 2 days ago' / 'Added 1 month ago' -> datetime"""
    if not isinstance(txt, str) or not txt:
        return None
    m = re.search(r"(\d+)\s*(second|minute|hour|day|week|month|year)", txt.lower())
    if not m:
        return None
    n, unit = int(m.group(1)), m.group(2)
    days = {"second": 1 / 86400, "minute": 1 / 1440, "hour": 1 / 24, "day": 1,
            "week": 7, "month": 30, "year": 365}[unit]
    return now - timedelta(days=n * days)


def _label(card, name):
    el = card.xpath(f'.//*[@aria-label="{name}"]')
    return el[0].text_content().strip() if el else None


def _split_location(loc, city):
    """'Callachi Cooperative Housing Society, Gulshan-e-Iqbal - Block 10-A' -> area, sub_area"""
    if not loc:
        return None, None
    parts = [p.strip() for p in loc.split(",") if p.strip()]
    if len(parts) > 1 and parts[-1].lower() == city.lower():
        parts = parts[:-1]
    if not parts:
        return None, None
    area = parts[-1].split(" - ")[0].strip()          # "Gulshan-e-Iqbal - Block 10-A" -> "Gulshan-e-Iqbal"
    sub = parts[0] if len(parts) > 1 else (parts[-1] if " - " in parts[-1] else None)
    return area, sub


def parse_cards(page_html, city, category, now):
    """Parse one search-result page -> list of row dicts."""
    tree = lxml_html.fromstring(page_html)
    meta = CATEGORIES[category]
    rows = []
    for card in tree.xpath("//article"):
        href = card.xpath('.//a[@aria-label="Listing link"]/@href')
        if not href:
            continue
        m = re.search(r"-(\d+)-\d+-\d+\.html", href[0])
        if not m:
            continue
        price_txt = _label(card, "Price")
        area_txt = _label(card, "Area")
        loc = _label(card, "Location")
        a_val, a_unit, a_sqft = parse_area(area_txt)
        area_name, sub_area = _split_location(loc, city)
        added_raw = _label(card, "Listing creation date")
        posted = parse_added(added_raw, now)
        beds, baths = _label(card, "Beds"), _label(card, "Baths")
        price = parse_price(price_txt)
        desc = [t.strip() for t in card.xpath('.//*[not(@aria-label)]/text()')
                if len(t.strip()) > 60]
        rows.append({
            "listing_id": m.group(1),
            "url": BASE_URL + href[0],
            "category": category,
            "purpose": meta["purpose"],
            "city": city,
            "property_type": _label(card, "Property type"),
            "title": _label(card, "Title"),
            "price": price,
            "price_raw": price_txt,
            "area_value": a_val,
            "area_unit": a_unit,
            "area_sqft": a_sqft,
            "area_raw": area_txt,
            "price_per_sqft": (price / a_sqft) if price and a_sqft else None,
            "bedrooms": int(beds) if beds and beds.isdigit() else None,
            "bathrooms": int(baths) if baths and baths.isdigit() else None,
            "location_raw": loc,
            "area": area_name,
            "sub_area": sub_area,
            "description": desc[0] if desc else None,
            "added_raw": added_raw,
            "updated_raw": _label(card, "Listing updated date"),
            "posted_date": posted.strftime("%Y-%m-%d") if posted else None,
        })
    return rows


def parse_total(page_html):
    """'1 to 25 of 12,879 Plots' -> 12879"""
    m = re.search(r"\d+\s+to\s+\d+\s+of\s+([\d,]+)", page_html)
    return int(m.group(1).replace(",", "")) if m else None


# ---------------------------------------------------------------------------
# SCANNING
# ---------------------------------------------------------------------------
SAFE_PAGE_LIMIT = 9500          # a search shows at most 10,000 ads; split anything bigger
PRICE_TOP = 50_000_000_000      # 5 Arab: above any real price


def _url(path, slug, page, sort, lo=None, hi=None):
    q = f"?sort={sort}"
    if lo is not None:
        q += f"&price_min={int(lo)}&price_max={int(hi)}"
    return f"{BASE_URL}/{path}/{slug}-{page}.html{q}"


def _walk(path, slug, sort, city, category, now, seen, lo=None, hi=None, first_html=None):
    """Walk pages 1..400 of one search. Returns (rows, hit_cap)."""
    out, hit_cap = [], False
    for page in range(1, MAX_PAGES + 1):
        if page == 1 and first_html is not None:
            page_html = first_html
        else:
            page_html = _get(_url(path, slug, page, sort, lo, hi))
        if page_html is None:
            break                                        # 404 = end of results
        rows = parse_cards(page_html, city, category, now)
        if not rows:
            break
        new = [r for r in rows if r["listing_id"] not in seen]
        for r in new:
            seen.add(r["listing_id"])
        out.extend(new)
        if not new and page > 3:                         # Zameen repeating itself: stop
            break
        if page == MAX_PAGES:
            hit_cap = True
    return out, hit_cap


def _scan_band(path, slug, city, category, now, seen, lo=None, hi=None, depth=0):
    """All ads of one search, optionally restricted to a price band [lo, hi].
    Too big for one search (> ~10,000)? Split the price range in two and recurse."""
    first = _get(_url(path, slug, 1, "date_desc", lo, hi))
    if first is None:
        return []
    total = parse_total(first)
    if total is None or total <= SAFE_PAGE_LIMIT:
        rows, _ = _walk(path, slug, "date_desc", city, category, now, seen, lo, hi, first)
        return rows
    lo_, hi_ = (0 if lo is None else lo), (PRICE_TOP if hi is None else hi)
    mid = int((max(lo_, 100_000) * hi_) ** 0.5) if hi_ / max(lo_, 100_000) > 4 else (lo_ + hi_) // 2
    if depth >= 40 or not (lo_ < mid < hi_):
        # cannot split further (a huge pile of ads at one price): use several orderings
        rows, _ = _walk(path, slug, "date_desc", city, category, now, seen, lo, hi, first)
        for sort in ("date_asc", "price_asc", "price_desc"):
            more, _ = _walk(path, slug, sort, city, category, now, seen, lo, hi)
            rows += more
        return rows
    rows = _scan_band(path, slug, city, category, now, seen, lo_, mid, depth + 1)
    rows += _scan_band(path, slug, city, category, now, seen, mid + 1, hi_, depth + 1)
    return rows


def scan_category_city(category, city, city_id, now):
    path = CATEGORIES[category]["path"]
    first = _get(_url(path, f"{city}-{city_id}", 1, "date_desc"))
    total = parse_total(first) if first else None
    rows = _scan_band(path, f"{city}-{city_id}", city, category, now, set())
    note = ""
    if total and len(rows) < total * 0.95:
        note = f"  <-- only {len(rows)/total:.0%} of Zameen's printed total"
    print(f"[{category}/{city}] {len(rows):,} ads (Zameen says {total}){note}")
    complete = bool(rows) and (not total or len(rows) >= total * 0.9)
    return rows, complete


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def _out_file(category):
    return f"zameen_cat_{category}.parquet"


def _merge(category, fresh, scanned_cities, now_str):
    """Merge a fresh snapshot with the saved file. Ads of a fully scanned city that are
    missing from the fresh snapshot become is_live = 0 (sold/removed).
    Returns (merged, price_changes)."""
    fresh["is_live"] = 1
    fresh["first_seen"] = now_str
    fresh["last_seen"] = now_str
    f = _out_file(category)
    if not os.path.exists(f):
        return fresh, pd.DataFrame()
    old = pd.read_parquet(f)
    old["listing_id"] = old["listing_id"].astype(str)
    fs = old.set_index("listing_id")["first_seen"].to_dict()
    fresh["first_seen"] = fresh["listing_id"].map(fs).fillna(now_str)
    # ads whose asking price changed since the last run
    prev = old.drop_duplicates("listing_id").set_index("listing_id")["price"]
    chk = fresh[fresh["listing_id"].isin(prev.index)][["listing_id", "city", "area", "property_type", "price", "url"]].copy()
    chk["old_price"] = chk["listing_id"].map(prev)
    chg = chk[(chk["old_price"].notna()) & (chk["price"].notna()) & (chk["old_price"] != chk["price"])].copy()
    chg = chg.rename(columns={"price": "new_price"})
    chg["date"] = now_str
    chg["category"] = category
    rest = old[~old["listing_id"].isin(set(fresh["listing_id"]))].copy()
    gone = rest["city"].isin(scanned_cities)
    rest.loc[gone, "is_live"] = 0
    return pd.concat([rest, fresh], ignore_index=True), chg


# ---------------------------------------------------------------------------
# WEEKLY HISTORY (small files, so trends can be drawn after a few weeks)
#   zameen_cat_trend.parquet          date, category, level, city, area, property_type, n, median_price, ...
#   zameen_cat_price_changes.parquet  date, category, listing_id, old_price, new_price, ...
# ---------------------------------------------------------------------------
TREND_FILE = "zameen_cat_trend.parquet"
CHANGES_FILE = "zameen_cat_price_changes.parquet"


def _agg(g):
    return pd.Series({"n": len(g), "median_price": g["price"].median(),
                      "p25": g["price"].quantile(.25), "p75": g["price"].quantile(.75),
                      "median_ppsqft": g["price_per_sqft"].median()})


def _snapshot_rows(live, category, date_str):
    """live: DataFrame with city, area, property_type, price, price_per_sqft"""
    live = live.dropna(subset=["price"]).copy()
    live["area"] = live["area"].astype(str).replace("nan", "")
    live["property_type"] = live["property_type"].astype(str).replace("nan", "")
    out = []
    for level, keys in (("city", ["city"]), ("area", ["city", "area"]), ("type", ["city", "property_type"])):
        g = live.groupby(keys, observed=True)[["price", "price_per_sqft"]].apply(_agg).reset_index()
        for col in ("city", "area", "property_type"):
            if col not in g.columns:
                g[col] = ""
        g["level"] = level
        out.append(g)
    res = pd.concat(out, ignore_index=True)
    res["date"] = date_str
    res["category"] = category
    return res[res["n"] >= 3]


def _append_trend(rows, cities_replaced):
    if rows.empty:
        return
    if os.path.exists(TREND_FILE):
        old = pd.read_parquet(TREND_FILE)
        drop = (old["date"] == rows["date"].iloc[0]) & (old["category"] == rows["category"].iloc[0]) \
            & (old["city"].isin(cities_replaced))
        rows = pd.concat([old[~drop], rows], ignore_index=True)
    rows.to_parquet(TREND_FILE, index=False)


def record_history(category, merged, changes, scanned_cities, date_str):
    live = merged[merged["is_live"] == 1]
    live = live[live["city"].isin(scanned_cities)]
    _append_trend(_snapshot_rows(live, category, date_str), set(scanned_cities))
    if changes is not None and not changes.empty:
        if os.path.exists(CHANGES_FILE):
            old = pd.read_parquet(CHANGES_FILE)
            old = old[~((old["date"] == date_str) & (old["category"] == category))]
            changes = pd.concat([old, changes], ignore_index=True)
        changes.to_parquet(CHANGES_FILE, index=False)


def snapshot_homes(master="zameen_master_listings.parquet"):
    """Add this week's Homes-for-sale medians to the trend file (called by build_master)."""
    if not os.path.exists(master):
        return
    h = pd.read_parquet(master, columns=["city", "breadcrumb_area", "type", "area_raw", "price_numeric", "is_live"])
    h = h[h["is_live"] != 0]
    parsed = h["area_raw"].map(lambda t: parse_area(t)[2])
    h = pd.DataFrame({"city": h["city"], "area": h["breadcrumb_area"], "property_type": h["type"],
                      "price": pd.to_numeric(h["price_numeric"], errors="coerce"), "area_sqft": parsed})
    h["price_per_sqft"] = h["price"] / h["area_sqft"]
    date_str = datetime.now().strftime("%Y-%m-%d")
    _append_trend(_snapshot_rows(h, "homes_sale", date_str), set(h["city"].dropna().unique()))
    print(f"[history] Homes snapshot saved to {TREND_FILE}")


def results_cities(rows):
    return {r["city"] for r in rows}


def run_categories(categories=None, cities=None, workers=6):
    categories = list(categories or CATEGORIES)
    cities = list(cities or CITIES)
    for c in cities:
        if c not in CITIES:
            raise ValueError(f"unknown city {c!r}; add it to CITIES")
    for c in categories:
        if c not in CATEGORIES:
            raise ValueError(f"unknown category {c!r}; choose from {list(CATEGORIES)}")

    now = datetime.now()
    now_str = now.strftime("%Y-%m-%d")
    jobs = [(cat, city) for cat in categories for city in cities]
    results = {cat: [] for cat in categories}
    complete = {cat: set() for cat in categories}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(scan_category_city, cat, city, CITIES[city], now): (cat, city)
                for cat, city in jobs}
        for fu in as_completed(futs):
            cat, city = futs[fu]
            try:
                rows, ok = fu.result()
            except Exception as e:
                print(f"[{cat}/{city}] FAILED: {e}  (old data for this city is kept)")
                continue
            if rows:
                results[cat].extend(rows)
                if ok:                      # only a (nearly) full scan may mark missing ads as gone
                    complete[cat].add(city)

    for cat in categories:
        if not results[cat]:
            print(f"[{cat}] nothing collected - file not changed")
            continue
        fresh = pd.DataFrame(results[cat]).drop_duplicates("listing_id")
        merged, changes = _merge(cat, fresh, complete[cat], now_str)
        merged.to_parquet(_out_file(cat), index=False)
        record_history(cat, merged, changes, complete[cat] or set(results_cities(results[cat])), now_str)
        live = int((merged["is_live"] == 1).sum())
        print(f"==> {_out_file(cat)}: {len(merged):,} rows, {live:,} live")
    print("done")
