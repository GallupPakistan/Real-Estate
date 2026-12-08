"""
Dashboard pages for Plots / Commercial / Rentals.
Called from zameen_dashboard.py:  render_segment("Plots for Sale")
Data: zameen_cat_<category>.parquet (made by zameen_categories.py)
"""
import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

ACCENT = "#16a34a"
ACCENT3 = "#3b82f6"
TEMPLATE = "plotly_white"
MARLA_SQFT = 272.25

SEGMENTS = {
    "Plots for Sale":      dict(key="plots_sale",      rent=False, kind="plots",       icon="🏞️"),
    "Commercial for Sale": dict(key="commercial_sale", rent=False, kind="commercial",  icon="🏢"),
    "Rent - Houses":       dict(key="rent_houses",     rent=True,  kind="residential", icon="🏠"),
    "Rent - Flats":        dict(key="rent_flats",      rent=True,  kind="residential", icon="🏬"),
    "Rent - Commercial":   dict(key="rent_commercial", rent=True,  kind="commercial",  icon="🏪"),
}

COLS = ["listing_id", "url", "city", "property_type", "title", "price", "area_sqft", "area_raw",
        "bedrooms", "bathrooms", "area", "sub_area", "first_seen", "last_seen", "is_live", "added_raw"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def fmt_price(v):
    if pd.isna(v):
        return "-"
    if v >= 1e9:
        return f"PKR {v/1e9:.2f} Arab"
    if v >= 1e7:
        return f"PKR {v/1e7:.2f} Crore"
    if v >= 1e5:
        return f"PKR {v/1e5:.1f} Lakh"
    return f"PKR {v:,.0f}"


def fmt_short(v):
    if pd.isna(v):
        return "-"
    if v >= 1e9:
        return f"{v/1e9:.2f} Arab"
    if v >= 1e7:
        return f"{v/1e7:.2f} Cr"
    if v >= 1e5:
        return f"{v/1e5:.1f} Lac"
    return f"{v:,.0f}"


def _style(fig, height=380, r=10):
    fig.update_layout(template=TEMPLATE, height=height, margin=dict(l=10, r=r, t=30, b=10),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#334155", size=12))
    return fig


def _bar(df, x, y, text=None, horizontal=False, height=380, color=ACCENT, tx=None, ty=None):
    if horizontal:
        fig = px.bar(df, x=y, y=x, text=text, orientation="h", color_discrete_sequence=[color])
        fig.update_layout(yaxis=dict(autorange="reversed"), xaxis_title=ty, yaxis_title=tx)
    else:
        fig = px.bar(df, x=x, y=y, text=text, color_discrete_sequence=[color])
        fig.update_layout(xaxis_title=tx, yaxis_title=ty)
    fig.update_traces(textposition="outside", cliponaxis=False, marker=dict(line=dict(width=0)),
                      textfont=dict(size=12, color="#0f172a"))
    return _style(fig, height, r=(90 if horizontal else 10))


def _pie(df, names, values, height=360):
    fig = px.pie(df, names=names, values=values, hole=0.5,
                 color_discrete_sequence=px.colors.sequential.Greens_r)
    fig.update_traces(textinfo="percent+value", textposition="outside",
                      marker=dict(line=dict(color="#ffffff", width=2)))
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.05))
    return _style(fig, height)


@st.cache_resource(max_entries=2, show_spinner="Loading data...")
def _load(key):
    f = f"zameen_cat_{key}.parquet"
    if not os.path.exists(f):
        return None
    cols = [c for c in COLS if c]
    df = pd.read_parquet(f)
    df = df[[c for c in cols if c in df.columns]].copy()
    for c in ("city", "property_type", "area", "sub_area"):
        if c in df.columns:
            df[c] = df[c].astype("category")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["area_sqft"] = pd.to_numeric(df["area_sqft"], errors="coerce")
    if "is_live" not in df.columns:
        df["is_live"] = 1
    df = df[df["price"] > 0]
    return df.reset_index(drop=True)


def _quantile_options(s, n=60):
    s = s.dropna()
    if s.empty:
        return [0.0, 1.0]
    q = np.unique(np.quantile(s, np.linspace(0, 1, n + 1)))
    return [float(v) for v in q]


def _price_buckets(rent):
    if rent:
        edges = [0, 50_000, 1e5, 2e5, 5e5, 1e6, np.inf]
        labels = ["< 50k", "50k - 1 Lac", "1 - 2 Lac", "2 - 5 Lac", "5 - 10 Lac", "10 Lac +"]
    else:
        edges = [0, 5e6, 1e7, 2e7, 5e7, 1e8, 5e8, np.inf]
        labels = ["< 50 Lac", "50 Lac - 1 Cr", "1 - 2 Cr", "2 - 5 Cr", "5 - 10 Cr", "10 - 50 Cr", "50 Cr +"]
    return edges, labels


UNITS = {"Sq. Ft.": 1.0, "Marla": MARLA_SQFT, "Sq. Yd.": 9.0}


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def render_segment(segment):
    cfg = SEGMENTS[segment]
    key, rent, kind = cfg["key"], cfg["rent"], cfg["kind"]
    df = _load(key)
    st.markdown(f"""
    <div class="dash-header">
        <h1>{cfg['icon']} {segment}</h1>
        <p>{'Monthly asking rents' if rent else 'Asking prices'} from Zameen.com listings</p>
    </div>""", unsafe_allow_html=True)
    if df is None or df.empty:
        st.info("Data for this market is not available yet.")
        st.stop()

    k = lambda name: f"{key}_{name}"
    price_word = "Rent / month" if rent else "Price"

    # ---------------- sidebar filters ----------------
    sb = st.sidebar
    sb.markdown("---")
    sb.markdown("## 🔎 Filters")
    pool = df
    if (df["is_live"] == 0).any():
        status = sb.radio("Ad status", ["Live ads", "Old / sold ads", "All ads"], key=k("status"))
        if status == "Live ads":
            pool = pool[pool["is_live"] != 0]
        elif status == "Old / sold ads":
            pool = pool[pool["is_live"] == 0]
    city = sb.selectbox("City", ["All Cities"] + sorted(pool["city"].dropna().unique()), key=k("city"))
    if city != "All Cities":
        pool = pool[pool["city"] == city]
    area_opts = pool["area"].value_counts()
    area_opts = list(area_opts[area_opts > 0].index)
    area = sb.selectbox("Area", ["All Areas"] + area_opts, key=k("area"))
    if area != "All Areas":
        pool = pool[pool["area"] == area]
    types = sorted(pool["property_type"].dropna().unique())
    if len(types) > 1:
        sel_types = sb.multiselect("Property type", types, default=types, key=k("types"))
        pool = pool[pool["property_type"].isin(sel_types)]
    if pool.empty:
        st.warning("No listings match these filters.")
        st.stop()
    opts = _quantile_options(pool["price"])
    if len(opts) > 2:
        lo, hi = sb.select_slider(price_word, options=opts, value=(opts[0], opts[-1]),
                                  format_func=fmt_short, key=k("price"))
        pool = pool[(pool["price"] >= lo) & (pool["price"] <= hi)]
    sopts = _quantile_options(pool["area_sqft"])
    if len(sopts) > 2:
        slo, shi = sb.select_slider("Size (sq ft)", options=sopts, value=(sopts[0], sopts[-1]),
                                    format_func=lambda v: f"{v:,.0f}", key=k("size"))
        pool = pool[(pool["area_sqft"] >= slo) & (pool["area_sqft"] <= shi) | pool["area_sqft"].isna()]
    if pool["bedrooms"].notna().mean() > 0.3:
        beds = sorted(int(b) for b in pool["bedrooms"].dropna().unique() if b <= 12)
        sel_beds = sb.multiselect("Bedrooms", beds, key=k("beds"))
        if sel_beds:
            pool = pool[pool["bedrooms"].isin(sel_beds)]
    if kind == "plots":
        default_unit = "Marla"
    elif kind == "commercial":
        default_unit = "Sq. Ft."
    else:
        default_unit = "Sq. Ft."
    unit = sb.selectbox("Show price per", list(UNITS), index=list(UNITS).index(default_unit), key=k("unit"))
    sb.caption(f"📊 **{len(pool):,}** listings match these filters")
    if pool.empty:
        st.warning("No listings match these filters.")
        st.stop()

    pool = pool.copy()
    per = f"{'rent ' if rent else ''}per {unit}"
    pool["ppu"] = pool["price"] / pool["area_sqft"] * UNITS[unit]

    tabs = st.tabs(["📊 Overview", "🗺️ Areas", "🔍 Browse Listings"])

    # ---------------- Overview ----------------
    with tabs[0]:
        trimmed = pool["price"].clip(upper=pool["price"].quantile(0.99))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Listings", f"{len(pool):,}")
        c2.metric(f"Median {price_word.lower()}", fmt_price(pool["price"].median()))
        c3.metric(f"Average {price_word.lower()}*", fmt_price(trimmed.mean()))
        c4.metric(f"Median {per}", fmt_price(pool["ppu"].median()))
        st.caption("*Average ignores the most extreme 1% of prices so a few giant listings do not distort it. "
                   "The median is the safer number.")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("① Listings by City")
            cc = pool["city"].value_counts().reset_index()
            cc.columns = ["city", "count"]
            cc["label"] = cc["count"].map("{:,}".format)
            st.plotly_chart(_bar(cc, "city", "count", text="label", tx="City", ty="Listings"),
                            use_container_width=True)
        with c2:
            st.subheader("② Property Type Split")
            tt = pool["property_type"].value_counts().reset_index()
            tt.columns = ["type", "count"]
            st.plotly_chart(_pie(tt, "type", "count"), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader(f"③ {price_word} Ranges")
            edges, labels = _price_buckets(rent)
            b = pd.cut(pool["price"], edges, labels=labels, right=False).value_counts().reindex(labels).fillna(0)
            bd = pd.DataFrame({"range": labels, "count": b.values.astype(int)})
            bd["label"] = bd["count"].map("{:,}".format)
            st.plotly_chart(_bar(bd, "range", "count", text="label", tx=price_word, ty="Listings"),
                            use_container_width=True)
        with c2:
            if kind == "plots":
                st.subheader("④ Plot Size (Marla)")
                m = pool["area_sqft"] / MARLA_SQFT
                edges = [0, 3, 5, 7, 10, 15, 20, 40, np.inf]
                labels = ["< 3", "3-5", "5-7", "7-10", "10-15", "15-20 (up to 1 Kanal)", "20-40 (1-2 Kanal)", "40+"]
                b = pd.cut(m, edges, labels=labels, right=False).value_counts().reindex(labels).fillna(0)
                sd = pd.DataFrame({"size": labels, "count": b.values.astype(int)})
                sd["label"] = sd["count"].map("{:,}".format)
                st.plotly_chart(_bar(sd, "size", "count", text="label", tx="Marla", ty="Listings"),
                                use_container_width=True)
            elif kind == "residential" and pool["bedrooms"].notna().any():
                st.subheader("④ Median Rent by Bedrooms")
                g = pool[pool["bedrooms"].between(1, 8)].groupby("bedrooms")["price"].agg(["median", "size"])
                g = g[g["size"] >= 5].reset_index()
                g["label"] = g["median"].map(fmt_short)
                g["bedrooms"] = g["bedrooms"].astype(int).astype(str) + " bed"
                st.plotly_chart(_bar(g, "bedrooms", "median", text="label", tx="Bedrooms", ty=price_word),
                                use_container_width=True)
            else:
                st.subheader(f"④ Median {price_word} by Type")
                g = pool.groupby("property_type", observed=True)["price"].agg(["median", "size"])
                g = g[g["size"] >= 5].reset_index()
                g["label"] = g["median"].map(fmt_short)
                st.plotly_chart(_bar(g, "property_type", "median", text="label", tx="Type", ty=price_word),
                                use_container_width=True)

        st.subheader("⑤ City Comparison")
        cmp_ = pool.groupby("city", observed=True).agg(
            Listings=("price", "size"), Median=("price", "median"),
            P25=("price", lambda s: s.quantile(.25)), P75=("price", lambda s: s.quantile(.75)),
            PerUnit=("ppu", "median")).reset_index().sort_values("Listings", ascending=False)
        show = pd.DataFrame({
            "City": cmp_["city"].astype(str), "Listings": cmp_["Listings"],
            f"Median {price_word.lower()}": cmp_["Median"].map(fmt_price),
            "Middle 50% from": cmp_["P25"].map(fmt_short), "to": cmp_["P75"].map(fmt_short),
            f"Median {per}": cmp_["PerUnit"].map(fmt_price)})
        st.dataframe(show, use_container_width=True, hide_index=True)

    # ---------------- Areas ----------------
    with tabs[1]:
        st.subheader("Area rankings")
        c1, c2, c3 = st.columns(3)
        metric = c1.selectbox("Rank by", [f"Median {price_word.lower()}", f"Median {per}", "Number of listings"],
                              key=k("rank_metric"))
        min_n = c2.slider("Minimum listings per area", 3, 100, 10, key=k("minn"))
        top_n = c3.slider("Show top", 5, 40, 20, key=k("topn"))
        order = st.radio("Order", ["Highest first", "Lowest first"], horizontal=True, key=k("order"))
        g = pool.groupby(["city", "area"], observed=True).agg(
            listings=("price", "size"), median=("price", "median"), ppu=("ppu", "median")).reset_index()
        g = g[g["listings"] >= min_n]
        g["name"] = g["area"].astype(str) + (" (" + g["city"].astype(str) + ")" if city == "All Cities" else "")
        col = {"Number of listings": "listings"}.get(metric, "ppu" if "per" in metric else "median")
        if g.empty:
            st.info("No area has that many listings under the current filters. Lower the minimum.")
        else:
            g = g.sort_values(col, ascending=(order == "Lowest first")).head(top_n)
            g["label"] = g[col].map(lambda v: f"{v:,.0f}" if col == "listings" else fmt_short(v))
            st.plotly_chart(_bar(g, "name", col, text="label", horizontal=True,
                                 height=max(360, 26 * len(g) + 80), tx="Area", ty=metric),
                            use_container_width=True)
            t = pd.DataFrame({"Area": g["name"], "Listings": g["listings"],
                              f"Median {price_word.lower()}": g["median"].map(fmt_price),
                              f"Median {per}": g["ppu"].map(fmt_price)})
            st.dataframe(t, use_container_width=True, hide_index=True)

    # ---------------- Browse ----------------
    with tabs[2]:
        st.subheader("Browse listings")
        c1, c2 = st.columns([2, 1])
        q = c1.text_input("Search title, area or location", key=k("q"))
        sort = c2.selectbox("Sort by", ["Newest first", f"{price_word}: low to high",
                                        f"{price_word}: high to low", "Size: large to small"], key=k("sort"))
        v = pool
        if q:
            ql = q.lower()
            hay = (v["title"].fillna("").str.lower() + " " + v["area"].astype(str).str.lower()
                   + " " + v["sub_area"].astype(str).str.lower())
            v = v[hay.str.contains(ql, regex=False)]
        if sort.startswith("Newest"):
            v = v.sort_values(["first_seen", "listing_id"], ascending=False)
        elif "low to high" in sort:
            v = v.sort_values("price")
        elif "high to low" in sort:
            v = v.sort_values("price", ascending=False)
        else:
            v = v.sort_values("area_sqft", ascending=False)
        st.caption(f"{len(v):,} listings. Showing the first 1,000.")
        out = v.head(1000)
        tbl = pd.DataFrame({
            "City": out["city"].astype(str), "Area": out["area"].astype(str),
            "Sub-area": out["sub_area"].astype(str).replace("nan", ""),
            "Type": out["property_type"].astype(str),
            price_word: out["price"].map(fmt_price), "Size": out["area_raw"],
            "Beds": out["bedrooms"], "Baths": out["bathrooms"], "Title": out["title"],
            "First seen": out["first_seen"], "Link": out["url"]})
        st.dataframe(tbl, use_container_width=True, hide_index=True, height=520,
                     column_config={"Link": st.column_config.LinkColumn("Link", display_text="Open")})
    last = pd.to_datetime(df["last_seen"], errors="coerce").max()
    st.caption(f"Data last refreshed: {last:%d %b %Y}" if pd.notna(last) else "")
