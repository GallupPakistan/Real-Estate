"""
Zameen.com — Master File Builder
-------------------------------------
Combines all per-city zameen_details_*.csv files + the trend history file
into ONE master Excel workbook, ready for the Streamlit dashboard and for
weekly updates.

Run in Jupyter:
    from zameen_build_master import build_master
    build_master()

Output:
    zameen_master.xlsx
      - Sheet "Listings": every property, every city, deduplicated by listing_id
      - Sheet "TrendHistory": monthly price history per unique trend_id
"""

import glob
import re
import csv
import pandas as pd


def _robust_read_csv(path):
    """
    Reads a details CSV with Python's csv module (pandas would silently DROP
    rows with formatting quirks).

    SCHEMA-DRIFT FIX: older files were created with a header that has NO
    `trend_id` column, but newer scraper runs append rows WITH `trend_id`
    (right after `trend_available`), so one file ends up with 29-column and
    30-column rows under a 29-column header. Reading that blindly shifts every
    trend column of the 30-column rows by one place (wrong avg price, wrong
    growth %, empty scraped_at). Here each row is re-aligned by its length.
    """
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        has_tid = "trend_id" in header
        if has_tid:
            full = header
        else:
            i = header.index("trend_available") + 1
            full = header[:i] + ["trend_id"] + header[i:]
        n_old, n_new = len(full) - 1, len(full)
        rows = []
        for row in reader:
            if not row:
                continue
            if has_tid:
                vals = row[:n_new] + [None] * (n_new - len(row))
            elif len(row) == n_new:          # new-style row under old header
                vals = row
            else:                            # old-style row: no trend_id value
                row = row[:n_old] + [None] * (n_old - len(row))
                vals = row[:i] + [None] + row[i:]
            rows.append(vals)
    return pd.DataFrame(rows, columns=full)


def build_master(details_glob="zameen_details_*.csv",
                  trend_history_csv="zameen_trend_history.csv",
                  listing_map_csv="zameen_listing_trend_map.csv",
                  output_xlsx="zameen_master.xlsx"):

    files = glob.glob(details_glob)
    print(f"Found {len(files)} details files: {files}")

    dfs = []
    for f in files:
        try:
            df = _robust_read_csv(f)
        except Exception as e:
            print(f"[warning] could not fully read {f}: {e} — skipping this file")
            continue
        # Derive city from filename: zameen_details_{city}_homes.csv -> {city}
        m = re.search(r"zameen_details_([a-z]+)_", f, re.IGNORECASE)
        city_name = m.group(1).capitalize() if m else "Unknown"
        df["city"] = city_name
        dfs.append(df)

    if not dfs:
        print("No details files found — run Step 2 for at least one city first.")
        return None

    listings = pd.concat(dfs, ignore_index=True)
    before = len(listings)
    listings = listings.drop_duplicates(subset="listing_id", keep="last")
    print(f"Combined listings: {before} rows -> {len(listings)} after de-dup")

    # The robust csv-based reader treats every column as text — convert the
    # genuinely numeric ones back so the dashboard can sort/filter correctly.
    numeric_cols = [
        "bedrooms", "bathrooms", "trend_avg_price", "trend_avg_price_per_sqft",
        "trend_change_pct_overall", "trend_change_pct_6mo",
        "trend_change_pct_1yr", "trend_change_pct_2yr",
    ]
    for col in numeric_cols:
        if col in listings.columns:
            listings[col] = pd.to_numeric(listings[col], errors="coerce")

    # Backfill missing trend_id (older files scraped before this field
    # existed) using the listing_id -> trend_id map built by
    # zameen_fetch_trend_history.py — without this, those rows can't be
    # linked to the TrendHistory sheet in the dashboard.
    try:
        listing_map = pd.read_csv(listing_map_csv, dtype=str)
        listing_map["listing_id"] = listing_map["listing_id"].astype(str)
        listings["listing_id"] = listings["listing_id"].astype(str)

        if "trend_id" not in listings.columns:
            listings["trend_id"] = None

        listings = listings.merge(
            listing_map, on="listing_id", how="left", suffixes=("", "_mapped")
        )
        listings["trend_id"] = listings["trend_id"].fillna(listings["trend_id_mapped"])
        listings = listings.drop(columns=["trend_id_mapped"])
        filled = listings["trend_id"].notna().sum()
        print(f"trend_id backfilled — {filled}/{len(listings)} listings now have a trend_id")
    except FileNotFoundError:
        print(f"[warning] {listing_map_csv} not found — trend_id may be missing for older "
              f"scrapes, meaning some listings won't link to the trend chart. "
              f"Run zameen_fetch_trend_history.py first.")

    # Zameen's trend API is blocked -> fill area/trend for new-layout ads from known ads
    listings = _infer_area_and_trend(listings)
    listings = _add_live_flags(listings)

    # Numeric price for easier filtering/sorting in the dashboard
    listings["price_numeric"] = listings["price_raw"].apply(_parse_price_to_numeric)

    # Sanitize text columns — descriptions/amenities can contain control
    # characters (from copy-pasted ad text) that are illegal in XML and
    # corrupt the .xlsx file, triggering Excel's "problem with content" repair dialog.
    listings = _sanitize_for_excel(listings)

    try:
        trend_history = pd.read_csv(trend_history_csv)
        print(f"Trend history: {len(trend_history)} monthly data points across "
              f"{trend_history['trend_id'].nunique()} unique series")
    except FileNotFoundError:
        trend_history = pd.DataFrame(columns=[
            "trend_id", "month_year", "value", "avg_price", "avg_price_per_sqft", "change_percentage"
        ])
        print("No trend history file found yet — TrendHistory sheet will be empty. "
              "Run zameen_fetch_trend_history.py first for full charts.")

    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        listings.to_excel(writer, sheet_name="Listings", index=False)
        trend_history.to_excel(writer, sheet_name="TrendHistory", index=False)

    _export_parquet(output_xlsx)

    print(f"\nDONE — master file saved: {output_xlsx}")
    print(f"  Listings sheet: {len(listings)} rows")
    print(f"  TrendHistory sheet: {len(trend_history)} rows")
    return output_xlsx


# ---------------------------------------------------------------------------
# AREA / TREND INFERENCE (needed since Zameen put its areaTrends API behind a
# JavaScript bot-check in Dec 2026: new ads come back without breadcrumb_area /
# trend_id). We fill them from ads that DO have them:
#   location text ("Sunfort Gardens, Lahore") -> area / sub-area / project
#   plot size                                 -> land_group (3-marla ... 2-kanal-plus)
#   (city, area, sub-area, land_group)        -> trend_id (+ its trend stats)
# Rows filled this way get area_inferred = True.
# ---------------------------------------------------------------------------

_OLD_LOC_TAIL = re.compile(
    r",\s*(?:Punjab|Sindh|Khyber Pakhtunkhwa|Balochistan|Islamabad Capital(?: Territory)?|"
    r"Azad Jammu and Kashmir|Gilgit[- ]Baltistan)\s*$", re.I)


def _norm_name(x):
    return re.sub(r"[^a-z0-9]+", " ", str(x).lower()).strip()


def _to_marla(area_raw):
    if not isinstance(area_raw, str):
        return None
    m = re.match(r"\s*([\d,\.]+)\s*(Marla|Kanal|Sq\. Yd\.|Sq\. Ft\.|Sq\. M\.)", area_raw)
    if not m:
        return None
    try:
        v = float(m.group(1).replace(",", ""))
    except ValueError:
        return None
    return v * {"Marla": 1, "Kanal": 20, "Sq. Yd.": 1 / 30.25,
                "Sq. Ft.": 1 / 272.25, "Sq. M.": 1 / 25.29}[m.group(2)]


def _infer_area_and_trend(listings):
    import numpy as np
    from collections import Counter, defaultdict

    for c in ("breadcrumb_city", "breadcrumb_area", "breadcrumb_subarea",
              "breadcrumb_project", "trend_id", "land_group"):
        if c not in listings.columns:
            listings[c] = None
    # CSV text columns hold "" (not NaN) when empty - treat both as missing
    for c in ("breadcrumb_city", "breadcrumb_area", "breadcrumb_subarea",
              "breadcrumb_project", "trend_id", "land_group", "location_raw"):
        listings[c] = listings[c].where(listings[c].notna() & (listings[c].astype(str).str.strip() != ""), None)
    listings["area_inferred"] = False

    has_loc = listings["location_raw"].notna()
    is_new_style = has_loc & ~listings["location_raw"].fillna("").str.contains(_OLD_LOC_TAIL.pattern, flags=re.I, regex=True)
    need = is_new_style & listings["breadcrumb_area"].isna() & listings["trend_id"].isna()
    if not need.any():
        return listings

    known = listings[listings["breadcrumb_area"].notna() & listings["trend_id"].notna()]
    if known.empty:
        return listings

    # 1) name -> hierarchy, per city
    name_map = defaultdict(Counter)
    for city, a, sa, pr in zip(known["city"], known["breadcrumb_area"],
                               known["breadcrumb_subarea"], known["breadcrumb_project"]):
        if isinstance(pr, str):
            name_map[(city, _norm_name(pr))][(a, sa, pr)] += 1
        if isinstance(sa, str):
            name_map[(city, _norm_name(sa))][(a, sa, None)] += 1
        if isinstance(a, str):
            name_map[(city, _norm_name(a))][(a, None, None)] += 1
    name_best = {k: c.most_common(1)[0][0] for k, c in name_map.items()}

    # 2) plot size -> land_group  (modal group per 0.5-marla step)
    kn = known.assign(_m=known["area_raw"].map(_to_marla)).dropna(subset=["_m", "land_group"])
    kn["_k"] = (kn["_m"] * 2).round() / 2
    lg_tab = kn.groupby("_k")["land_group"].agg(lambda s: s.value_counts().index[0])
    lg_keys = lg_tab.index.to_numpy(dtype=float)
    lg_vals = lg_tab.to_numpy()

    # same mapping but specific to a sub-area / area (Zameen's size groups differ by area)
    kn["_sa"] = kn["breadcrumb_subarea"].fillna("")
    mode = lambda s_: s_.value_counts().index[0]
    lg_sub = kn.groupby(["city", "breadcrumb_area", "_sa", "_k"])["land_group"].agg(mode).to_dict()
    lg_area = kn.groupby(["city", "breadcrumb_area", "_k"])["land_group"].agg(mode).to_dict()

    def land_group_for(area_raw, city, a, sa):
        m = _to_marla(area_raw)
        if m is None or not len(lg_keys):
            return None
        k = round(m * 2) / 2
        v = lg_sub.get((city, a, sa or "", k)) or lg_area.get((city, a, k))
        if v is not None:
            return v
        return lg_vals[int(np.abs(lg_keys - k).argmin())]

    # 3) (city, area, subarea, land_group) -> trend_id ; trend_id -> stats
    kt = known.copy()
    kt["_sa"] = kt["breadcrumb_subarea"].fillna("")
    kt["_pr"] = kt["breadcrumb_project"].fillna("")
    tid_proj = (kt.groupby(["city", "breadcrumb_area", "_sa", "_pr", "land_group"])["trend_id"]
                  .agg(lambda s: s.value_counts().index[0]).to_dict())
    tid_map = (kt.groupby(["city", "breadcrumb_area", "_sa", "land_group"])["trend_id"]
                 .agg(lambda s: s.value_counts().index[0]).to_dict())
    stat_cols = [c for c in ("trend_avg_price", "trend_avg_price_per_sqft",
                             "trend_change_pct_overall", "trend_change_pct_6mo",
                             "trend_change_pct_1yr", "trend_change_pct_2yr") if c in listings.columns]
    stats = kt.dropna(subset=["trend_id"]).groupby("trend_id")[stat_cols].first().to_dict("index")
    bc_city = known.groupby("city")["breadcrumb_city"].agg(
        lambda s: s.dropna().value_counts().index[0] if s.notna().any() else None).to_dict()

    n_area = n_trend = 0
    for idx in listings.index[need]:
        city = listings.at[idx, "city"]
        parts = [p.strip() for p in str(listings.at[idx, "location_raw"]).split(",") if p.strip()]
        hit = None
        for p in parts:
            hit = name_best.get((city, _norm_name(p)))
            if hit:
                break
        if not hit:
            continue
        a, sa, pr = hit
        listings.at[idx, "breadcrumb_city"] = bc_city.get(city)
        listings.at[idx, "breadcrumb_area"] = a
        listings.at[idx, "breadcrumb_subarea"] = sa
        listings.at[idx, "breadcrumb_project"] = pr
        listings.at[idx, "area_inferred"] = True
        n_area += 1
        lg = land_group_for(listings.at[idx, "area_raw"], city, a, sa)
        tid = None
        if lg is not None:
            tid = tid_proj.get((city, a, sa or "", pr or "", lg)) or tid_map.get((city, a, sa or "", lg))
        if tid is not None:
            listings.at[idx, "land_group"] = lg
            listings.at[idx, "trend_id"] = tid
            for c, v in stats.get(tid, {}).items():
                listings.at[idx, c] = v
            if "trend_available" in listings.columns:
                listings.at[idx, "trend_available"] = "True"
            n_trend += 1

    print(f"Inferred area for {n_area}/{int(need.sum())} new-layout listings "
          f"({n_trend} also linked to a trend series)")
    return listings


def _add_live_flags(listings, live_pattern="zameen_live_ids_{city}.csv",
                    last_seen_csv="zameen_live_last_seen.csv"):
    """Adds is_live (1 = seen on Zameen in the latest live check, 0 = not seen, i.e.
    old/sold/removed, blank = this city has not been live-checked yet) and last_seen.
    Files come from zameen_live_check.py. Without those files both columns stay blank."""
    import os
    listings["is_live"] = float("nan")
    listings["last_seen"] = None
    ids = listings["listing_id"].astype(str)
    for city in listings["city"].dropna().unique():
        path = live_pattern.format(city=str(city).lower())
        if not os.path.exists(path):
            continue
        live_ids = set(pd.read_csv(path, dtype=str)["listing_id"])
        m = listings["city"] == city
        listings.loc[m, "is_live"] = ids[m].isin(live_ids).astype(float)
        print(f"Live check {city}: {int(listings.loc[m, 'is_live'].sum())} of {int(m.sum())} ads are live")
    if os.path.exists(last_seen_csv):
        ls = pd.read_csv(last_seen_csv, dtype=str).drop_duplicates("listing_id", keep="last")
        listings["last_seen"] = ids.map(dict(zip(ls["listing_id"], ls["last_seen"])))
    return listings


def _export_parquet(xlsx_path,
                    listings_parquet="zameen_master_listings.parquet",
                    trend_parquet="zameen_master_trend.parquet"):
    """
    Writes Parquet copies of both sheets for the dashboard (loads in ~0.2s and
    uses far less memory than the Excel file, which could crash Streamlit Cloud).
    Re-reads the saved Excel so the column types are EXACTLY what the dashboard
    always got from read_excel. Needs:  pip install pyarrow
    """
    try:
        listings = pd.read_excel(xlsx_path, sheet_name="Listings")
        trend = pd.read_excel(xlsx_path, sheet_name="TrendHistory")
        listings.to_parquet(listings_parquet, index=False, compression="zstd")
        trend.to_parquet(trend_parquet, index=False, compression="zstd")
        print(f"Parquet saved: {listings_parquet}, {trend_parquet}")
        try:                                    # keep a small weekly history of Homes medians (for trend charts)
            from zameen_categories import snapshot_homes
            snapshot_homes(listings_parquet)
        except Exception as e:
            print(f"[warning] weekly history not saved ({e})")
    except Exception as e:
        print(f"[warning] could not write parquet files ({e}) - the dashboard will fall back to Excel. "
              f"Install with: pip install pyarrow")



def _sanitize_for_excel(df):
    """Strip characters illegal in XML 1.0 (which .xlsx is built on) from all
    text columns, so the file doesn't trigger Excel's repair dialog."""
    import re
    illegal_re = re.compile(
        "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x84\x86-\x9f\ud800-\udfff\ufdd0-\ufdef\ufffe\uffff]"
    )
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(
            lambda v: illegal_re.sub("", v) if isinstance(v, str) else v
        )
    return df


def _parse_price_to_numeric(price_raw):
    """'PKR 1.25 Crore' -> 12500000.0, 'PKR 73.2 Lakh' -> 7320000.0, etc."""
    if not isinstance(price_raw, str):
        return None
    s = price_raw.replace("PKR", "").strip()
    try:
        if "Crore" in s:
            return float(s.replace("Crore", "").strip()) * 1_00_00_000
        if "Lakh" in s:
            return float(s.replace("Lakh", "").strip()) * 1_00_000
        if "Thousand" in s:
            return float(s.replace("Thousand", "").strip()) * 1_000
        return float(s.replace(",", "").strip())
    except (ValueError, AttributeError):
        return None


if __name__ == "__main__":
    build_master()