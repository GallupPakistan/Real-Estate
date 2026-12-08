"""
Dashboard pages for Plots / Commercial / Rentals (+ weekly trend and rental yield).
Called from zameen_dashboard.py:
    render_segment("Plots for Sale")
    render_homes_trend()                      # "Weekly Trend" page of the Homes market
Data: zameen_cat_<category>.parquet   (zameen_categories.py)
      zameen_cat_trend.parquet / zameen_cat_price_changes.parquet   (weekly history)
"""
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ACCENT = "#16a34a"        # brand green: single-series bars
ACCENT3 = "#3b82f6"
INK = "#0f172a"
INK2 = "#64748b"
GRID = "#e2e8f0"
TEMPLATE = "plotly_white"
MARLA_SQFT = 272.25
GREENS = ["#ecf8ef", "#bfe5c9", "#7fcb94", "#34a853", "#16803c", "#0b4f26"]
TREND_FILE = "zameen_cat_trend.parquet"
CHANGES_FILE = "zameen_cat_price_changes.parquet"
HOMES_FILE = "zameen_master_listings.parquet"

# One colour per city, fixed (colour follows the entity, never its rank).
CITY_COLORS = {"Lahore": "#257de0", "Karachi": "#f47230", "Islamabad": "#00b894", "Faisalabad": "#f2a600",
               "Multan": "#ee7fac", "Peshawar": "#008a17", "Quetta": "#6a4ce2", "Sialkot": "#ec4647",
               "Rawalpindi": "#9c4a1a", "Gujranwala": "#0891b2", "Hyderabad": "#7a7a1e"}
OTHER_COLOR = "#9ca3af"

SEGMENTS = {
    "Plots for Sale":      dict(key="plots_sale",      rent=False, kind="plots",       icon="🏞️", home=None),
    "Commercial for Sale": dict(key="commercial_sale", rent=False, kind="commercial",  icon="🏢", home=None),
    "Rent - Houses":       dict(key="rent_houses",     rent=True,  kind="residential", icon="🏠", home="House"),
    "Rent - Flats":        dict(key="rent_flats",      rent=True,  kind="residential", icon="🏬", home="Flat"),
    "Rent - Commercial":   dict(key="rent_commercial", rent=True,  kind="commercial",  icon="🏪", home=None),
}
COLS = ["listing_id", "url", "city", "property_type", "title", "price", "area_sqft", "area_raw",
        "bedrooms", "bathrooms", "area", "sub_area", "first_seen", "last_seen", "is_live"]
UNITS = {"Sq. Ft.": 1.0, "Marla": MARLA_SQFT, "Sq. Yd.": 9.0}

MARLA_EDGES = [0, 3, 5, 7, 10, 15, 20, 40, np.inf]
MARLA_LABELS = ["< 3 marla", "3-5", "5-7", "7-10", "10-15", "15-20", "1-2 kanal", "2+ kanal"]
SQFT_EDGES = [0, 500, 1000, 1500, 2500, 5000, np.inf]
SQFT_LABELS = ["< 500", "500-1,000", "1,000-1,500", "1,500-2,500", "2,500-5,000", "5,000+"]


# ---------------------------------------------------------------------------
# formatting + chart helpers
# ---------------------------------------------------------------------------
def _g(x, nd=2):
    t = f"{x:.{nd}f}"
    return t.rstrip("0").rstrip(".") if "." in t else t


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
        return f"{_g(v/1e9)} Arab"
    if v >= 1e7:
        return f"{_g(v/1e7)} Cr"
    if v >= 1e5:
        return f"{_g(v/1e5, 1)} Lac"
    if v >= 1e3:
        return f"{_g(v/1e3, 0)}k"
    return f"{v:,.0f}"


def city_color(c):
    return CITY_COLORS.get(str(c), OTHER_COLOR)


def _style(fig, height=380, r=10, t=10):
    fig.update_layout(
        template=TEMPLATE, height=height, margin=dict(l=10, r=r, t=t, b=10),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK2, size=12), showlegend=False,
        hoverlabel=dict(bgcolor="white", font_size=13, font_color=INK, bordercolor=GRID))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig


def _log_ticks(lo, hi):
    """Nice 1-2-5 tick values (and short labels) between lo and hi for a log axis."""
    lo, hi = max(lo, 1), max(hi, 2)
    vals = []
    for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1):
        for m in (1, 2, 5):
            v = m * 10 ** e
            if lo * 0.8 <= v <= hi * 1.25:
                vals.append(v)
    return vals, [fmt_short(v) for v in vals]


def _hbar(df, label, value, text, colors=None, height=None, hover=None, color=ACCENT):
    height = height or max(240, 34 * len(df) + 70)
    fig = go.Figure(go.Bar(
        x=df[value], y=df[label], orientation="h", text=df[text], textposition="outside", cliponaxis=False,
        marker=dict(color=colors if colors is not None else color, line=dict(width=0)),
        customdata=df[hover] if hover else None,
        hovertemplate=("%{customdata}<extra></extra>" if hover else "%{y}: %{x:,.0f}<extra></extra>"),
        textfont=dict(color=INK, size=12)))
    fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK, size=12), showgrid=False)
    fig.update_xaxes(showgrid=True, showticklabels=False, zeroline=False)
    return _style(fig, height, r=80)


def _vbar(x, y, text, hover, height=360, color=ACCENT, ytitle="Listings"):
    fig = go.Figure(go.Bar(x=x, y=y, text=text, textposition="outside", cliponaxis=False,
                           marker=dict(color=color, line=dict(width=0)), hovertext=hover, hoverinfo="text",
                           textfont=dict(color=INK, size=12)))
    fig.update_yaxes(title=ytitle)
    if ytitle != "Listings":
        vals = [v for v in y if pd.notna(v)]
        if vals and max(vals) > 0:
            raw = max(vals) / 4
            base = 10 ** np.floor(np.log10(raw))
            step = min((m * base for m in (1, 2, 2.5, 5, 10) if m * base >= raw), default=raw)
            tv = [step * i for i in range(0, int(max(vals) // step) + 2)]
            fig.update_yaxes(tickvals=tv, ticktext=[fmt_short(v) if v else "0" for v in tv])
    return _style(fig, height, t=30)


def _section(title, sub=None):
    st.markdown(f"<div class='seg-title'>{title}</div>" + (f"<div class='seg-sub'>{sub}</div>" if sub else ""),
                unsafe_allow_html=True)


def _heatmap(z, fmt=fmt_short, height=None, top=True, what="Median", log=True):
    zz = np.log10(z.where(z > 0)) if log else z
    fig = go.Figure(go.Heatmap(
        z=zz.values, x=[str(c) for c in z.columns], y=[str(i) for i in z.index], showscale=False, xgap=2, ygap=2,
        colorscale=GREENS, text=[[fmt(v) if pd.notna(v) else "" for v in row] for row in z.values],
        texttemplate="%{text}", textfont=dict(size=12),
        hovertemplate="%{y} / %{x}<br>" + what + " %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK))
    fig.update_xaxes(side=("top" if top else "bottom"), tickfont=dict(color=INK))
    return _style(fig, height or max(300, 42 * len(z) + 90))


def _bands(series, kind_key):
    """Size bands: marla for plots / houses, sq ft for the rest."""
    if kind_key in ("plots_sale", "rent_houses"):
        return pd.cut(series / MARLA_SQFT, MARLA_EDGES, labels=MARLA_LABELS, right=False), MARLA_LABELS, "marla"
    return pd.cut(series, SQFT_EDGES, labels=SQFT_LABELS, right=False), SQFT_LABELS, "sq ft"


@st.cache_resource(max_entries=2, show_spinner="Loading data...")
def _load(key):
    f = f"zameen_cat_{key}.parquet"
    if not os.path.exists(f):
        return None
    df = pd.read_parquet(f)
    df = df[[c for c in COLS if c in df.columns]].copy()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["area_sqft"] = pd.to_numeric(df["area_sqft"], errors="coerce")
    if "is_live" not in df.columns:
        df["is_live"] = 1
    df = df[df["price"] > 0].reset_index(drop=True)
    # the same property is often posted by several agents: flag the repeats
    # (same place, type, price, size, bedrooms AND the same title = the same advert posted again)
    tkey = df["title"].astype(str).str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    df["is_dup"] = pd.DataFrame({"c": df["city"], "a": df["area"], "t": df["property_type"], "p": df["price"],
                                 "s": df["area_sqft"], "b": df["bedrooms"], "k": tkey}).duplicated(keep="first")
    for c in ("city", "property_type", "area", "sub_area"):
        if c in df.columns:
            df[c] = df[c].astype("category")
    return df


@st.cache_data(show_spinner=False)
def _load_trend():
    t = pd.read_parquet(TREND_FILE) if os.path.exists(TREND_FILE) else pd.DataFrame()
    c = pd.read_parquet(CHANGES_FILE) if os.path.exists(CHANGES_FILE) else pd.DataFrame()
    return t, c


def _norm(x):
    return re.sub(r"[^a-z0-9]+", " ", str(x).lower()).strip()


@st.cache_data(show_spinner="Reading sale prices...")
def _homes_ref():
    """Median sale price per sq ft for Homes, by city / area (and sub-area), for the rental-yield tab."""
    if not os.path.exists(HOMES_FILE):
        return pd.DataFrame()
    h = pd.read_parquet(HOMES_FILE, columns=["city", "breadcrumb_area", "breadcrumb_subarea", "type", "area_raw",
                                             "price_numeric", "is_live"])
    h = h[(h["is_live"] != 0) & h["type"].isin(["House", "Flat"])]
    t = h["area_raw"].astype(str).str.replace(",", "", regex=False)
    num = pd.to_numeric(t.str.extract(r"([\d.]+)")[0], errors="coerce")
    unit = t.str.extract(r"[\d.]+\s*([A-Za-z. ]+)")[0].str.lower().fillna("")
    mult = np.select([unit.str.startswith("marla"), unit.str.startswith("kanal"),
                      unit.str.contains("sq. yd|sq yd|sqyd", regex=True), unit.str.contains("sq. m|sqm", regex=True),
                      unit.str.contains("sq. ft|sqft|sq ft", regex=True)],
                     [MARLA_SQFT, 20 * MARLA_SQFT, 9.0, 10.7639, 1.0], default=np.nan)
    h = pd.DataFrame({"city": h["city"].astype(str), "area": h["breadcrumb_area"], "sub": h["breadcrumb_subarea"],
                      "type": h["type"], "price": pd.to_numeric(h["price_numeric"], errors="coerce"),
                      "ppsqft": pd.to_numeric(h["price_numeric"], errors="coerce") / (num * mult)})
    h = h.replace([np.inf, -np.inf], np.nan).dropna(subset=["ppsqft"])
    out = []
    for lvl, col in (("area", "area"), ("sub", "sub")):
        g = h.dropna(subset=[col]).assign(key=lambda d: d[col].map(_norm)).groupby(["city", "key", "type"])
        g = g.agg(ppsqft=("ppsqft", "median"), price=("price", "median"), n=("ppsqft", "size")).reset_index()
        g["level"] = lvl
        out.append(g[g["n"] >= 5])
    return pd.concat(out, ignore_index=True)


_CSS = """
<style>
.seg-title {font-size:1.05rem; font-weight:700; color:#0f172a; margin:1.1rem 0 .1rem 0;}
.seg-sub {font-size:.82rem; color:#64748b; margin-bottom:.3rem;}
.insight {background:#f0fdf4; border:1px solid #bbf7d0; border-radius:12px; padding:.7rem 1rem;
          color:#14532d; font-size:.95rem; margin:.4rem 0 .8rem 0;}
.insight b {color:#052e16;}
</style>
"""


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def render_segment(segment):
    cfg = SEGMENTS[segment]
    key, rent, kind = cfg["key"], cfg["rent"], cfg["kind"]
    df = _load(key)
    st.markdown(_CSS, unsafe_allow_html=True)
    st.markdown(f"""
    <div class="dash-header">
        <h1>{cfg['icon']} {segment}</h1>
        <p>{'Monthly asking rents' if rent else 'Asking prices'} from Zameen.com listings</p>
    </div>""", unsafe_allow_html=True)
    st.sidebar.caption("👆 Use the filter card at the top of the page to narrow the data.")
    if df is None or df.empty:
        st.info("Data for this market is not available yet.")
        st.stop()

    k = lambda name: f"{key}_{name}"
    word = "Rent / month" if rent else "Price"
    has_old = bool((df["is_live"] == 0).any())

    def _reset():
        for kk in [kk for kk in st.session_state if str(kk).startswith(key + "_")]:
            del st.session_state[kk]

    # ---------------- filter card ----------------
    pool = df
    with st.container(border=True):
        r1 = st.columns([1.1, 1.5, 1.3, 1.3])
        city = r1[0].selectbox("City", ["All Cities"] + sorted(pool["city"].dropna().unique()), key=k("city"))
        if city != "All Cities":
            pool = pool[pool["city"] == city]
        area_opts = pool["area"].value_counts()
        area = r1[1].selectbox("Area", ["All Areas"] + list(area_opts[area_opts > 0].index), key=k("area"))
        if area != "All Areas":
            pool = pool[pool["area"] == area]
        types = sorted(pool["property_type"].dropna().unique())
        ptype = r1[2].selectbox("Property type", ["All types"] + types, key=k("type")) if len(types) > 1 else "All types"
        if ptype != "All types":
            pool = pool[pool["property_type"] == ptype]
        if has_old:
            status = r1[3].radio("Ads", ["Live", "Old / sold", "All"], horizontal=True, key=k("status"))
            pool = pool[pool["is_live"] != 0] if status == "Live" else (
                pool[pool["is_live"] == 0] if status == "Old / sold" else pool)
        if pool.empty:
            st.warning("No listings match these filters.")
            st.button("Reset filters", on_click=_reset, key=k("reset0"))
            st.stop()

        r2 = st.columns([1.5, 1.5, 1.1, 1.1])
        opts = [float(v) for v in np.unique(np.quantile(pool["price"].dropna(), np.linspace(0, 1, 61)))]
        if len(opts) > 2:
            lo, hi = r2[0].select_slider(word, options=opts, value=(opts[0], opts[-1]),
                                         format_func=fmt_short, key=k("price"))
            pool = pool[(pool["price"] >= lo) & (pool["price"] <= hi)]
        sv = pool["area_sqft"].dropna()
        sopts = [float(v) for v in np.unique(np.quantile(sv, np.linspace(0, 1, 61)))] if len(sv) else []
        if len(sopts) > 2:
            slo, shi = r2[1].select_slider("Size (sq ft)", options=sopts, value=(sopts[0], sopts[-1]),
                                           format_func=lambda v: f"{v:,.0f}", key=k("size"))
            pool = pool[((pool["area_sqft"] >= slo) & (pool["area_sqft"] <= shi)) | pool["area_sqft"].isna()]
        if pool["bedrooms"].notna().mean() > 0.3:
            beds = sorted(int(b) for b in pool["bedrooms"].dropna().unique() if b <= 12)
            sel = r2[2].multiselect("Bedrooms", beds, key=k("beds"))
            if sel:
                pool = pool[pool["bedrooms"].isin(sel)]
        unit = r2[3].selectbox("Price per", list(UNITS), index=(1 if kind == "plots" else 0), key=k("unit"))
        foot = st.columns([3, 2.4, 1])
        n_before_dup = len(pool)
        once = foot[1].checkbox("Count repeated ads once", value=True, key=k("dedupe"),
                                help="The same property is often posted by several agents. Tick to count it once.")
        if once:
            pool = pool[~pool["is_dup"]]
        foot[0].markdown(f"**{len(pool):,}** of {len(df):,} listings match"
                         + (f" ({n_before_dup - len(pool):,} repeated ads hidden)" if once and n_before_dup != len(pool) else ""))
        foot[2].button("Reset filters", on_click=_reset, key=k("reset"))
    if pool.empty:
        st.warning("No listings match these filters. Try widening the price or size range.")
        st.stop()

    pool = pool.copy()
    per = f"{'rent ' if rent else ''}per {unit}"
    pool["ppu"] = pool["price"] / pool["area_sqft"] * UNITS[unit]
    pool["size_u"] = pool["area_sqft"] / UNITS[unit]
    pool["band"], band_labels, band_unit = _bands(pool["area_sqft"], key)
    multi_city = pool["city"].nunique() > 1
    show_yield = cfg["home"] is not None

    names = ["📊 Overview", "🏙️ Compare Cities", "🗺️ Areas", "💸 Deals", "📈 Trends"]
    if show_yield:
        names.append("💰 Rental Yield")
    names.append("🔍 Browse Listings")
    tabs = dict(zip(["ov", "cmp", "area", "deal", "trend"] + (["yield"] if show_yield else []) + ["browse"],
                    st.tabs(names)))

    _tab_overview(tabs["ov"], pool, key, kind, rent, word, per, unit, band_labels, band_unit)
    _tab_cities(tabs["cmp"], pool, key, kind, rent, word, per, unit, band_labels, band_unit, multi_city)
    _tab_areas(tabs["area"], pool, key, rent, word, per, unit, multi_city, k)
    _tab_deals(tabs["deal"], pool, key, rent, word, per, multi_city, k)
    _tab_trends(tabs["trend"], key, rent, word, per, pool)
    if show_yield:
        _tab_yield(tabs["yield"], pool, cfg["home"], multi_city, k)
    _tab_browse(tabs["browse"], pool, word, k, segment)

    last = pd.to_datetime(df["last_seen"], errors="coerce").max()
    if pd.notna(last):
        st.caption(f"Data last refreshed: {last:%d %b %Y}. All figures are asking prices from Zameen.com adverts, "
                   "not final sale prices.")


# ======================= OVERVIEW =======================
def _tab_overview(tab, pool, key, kind, rent, word, per, unit, band_labels, band_unit):
    with tab:
        med = pool["price"].median()
        p25, p75 = pool["price"].quantile(.25), pool["price"].quantile(.75)
        c = st.columns(4)
        c[0].metric("Listings", f"{len(pool):,}")
        c[1].metric(f"Median {word.lower()}", fmt_price(med))
        c[2].metric("Typical range (middle 50%)", f"{fmt_short(p25)} – {fmt_short(p75)}")
        c[3].metric(f"Median {per}", fmt_price(pool["ppu"].median()))

        top_area = pool.groupby("area", observed=True)["price"].size().sort_values(ascending=False)
        ga = pool.groupby("area", observed=True).agg(n=("price", "size"), ppu=("ppu", "median"))
        ga = ga[ga["n"] >= 15]
        line = f"Half of these listings are between <b>{fmt_short(p25)}</b> and <b>{fmt_short(p75)}</b>"
        if len(top_area):
            line += f". Most listings: <b>{top_area.index[0]}</b> ({top_area.iloc[0]:,})"
        if len(ga) >= 2:
            line += f". Highest {per}: <b>{ga['ppu'].idxmax()}</b> ({fmt_short(ga['ppu'].max())})"
        st.markdown(f"<div class='insight'>{line}.</div>", unsafe_allow_html=True)

        a, b = st.columns(2)
        with a:  # 1
            _section("Where the listings are", "Number of listings per city")
            cc = pool["city"].value_counts().reset_index()
            cc.columns = ["city", "n"]
            cc["city"] = cc["city"].astype(str)
            cc["t"] = cc["n"].map("{:,}".format)
            share = (cc["n"] / cc["n"].sum() * 100).round(1).astype(str) + "% of listings"
            cc["h"] = cc["city"] + ": " + cc["t"] + " (" + share + ")"
            st.plotly_chart(_hbar(cc, "city", "n", "t", colors=[city_color(x) for x in cc["city"]], hover="h"),
                            use_container_width=True)
        with b:  # 2
            tt = pool["property_type"].astype(str).value_counts().reset_index()
            tt.columns = ["type", "n"]
            if len(tt) > 1:
                _section("What type", "Share of listings by property type")
                tt["pct"] = tt["n"] / tt["n"].sum() * 100
                tt["t"] = tt["pct"].map(lambda v: f"{v:.1f}%" if v >= 0.1 else "<0.1%")
                tt["h"] = tt["type"] + ": " + tt["n"].map("{:,}".format) + " listings"
                st.plotly_chart(_hbar(tt, "type", "pct", "t", hover="h", color="#34a853"), use_container_width=True)
            else:
                _section("Typical sizes", f"How many listings in each size band ({band_unit})")
                bb = pool["band"].value_counts().reindex(band_labels).fillna(0).astype(int)
                st.plotly_chart(_vbar(band_labels, bb.values, [f"{v:,}" for v in bb.values],
                                      [f"{l}: {v:,} listings" for l, v in zip(band_labels, bb.values)],
                                      color="#34a853"), use_container_width=True)

        a, b = st.columns(2)
        with a:  # 3
            _section(f"How {word.lower()} is spread", "Each bar = number of listings at that level; dashed line = median")
            lp = np.log10(pool["price"].clip(lower=1))
            lo_, hi_ = lp.quantile(.005), lp.quantile(.995)
            cnt, edges = np.histogram(lp.clip(lo_, hi_), bins=36, range=(lo_, hi_))
            mid = (edges[:-1] + edges[1:]) / 2
            hv = [f"{fmt_short(10**l)} – {fmt_short(10**h)}<br>{n:,} listings" for l, h, n in zip(edges[:-1], edges[1:], cnt)]
            fig = go.Figure(go.Bar(x=mid, y=cnt, marker=dict(color=ACCENT, line=dict(width=0)),
                                   hovertext=hv, hoverinfo="text", width=(edges[1] - edges[0]) * 0.9))
            tv, tt_ = _log_ticks(10 ** lo_, 10 ** hi_)
            fig.update_xaxes(tickvals=np.log10(tv), ticktext=tt_)
            fig.update_yaxes(title="Listings")
            fig.add_vline(x=np.log10(med), line_dash="dash", line_color=INK,
                          annotation_text=f"Median {fmt_short(med)}", annotation_position="top")
            st.plotly_chart(_style(fig, 360, t=30), use_container_width=True)
        with b:  # 4
            if kind == "plots":
                _section("Plot sizes", "How many listings in each plot size")
                bb = pool["band"].value_counts().reindex(band_labels).fillna(0).astype(int)
                st.plotly_chart(_vbar(band_labels, bb.values, [f"{v:,}" for v in bb.values],
                                      [f"{l}: {v:,} listings" for l, v in zip(band_labels, bb.values)]),
                                use_container_width=True)
            elif kind == "residential" and pool["bedrooms"].notna().any():
                _section("Rent by bedrooms", "Median monthly rent for each bedroom count (3+ listings)")
                g = pool[pool["bedrooms"].between(1, 8)].groupby("bedrooms")["price"].agg(["median", "size"])
                g = g[g["size"] >= 3].reset_index()
                g["bed"] = g["bedrooms"].astype(int).astype(str) + " bed"
                g["t"] = g["median"].map(fmt_short)
                g["h"] = g["bed"] + ": median " + g["median"].map(fmt_price) + " (" + g["size"].astype(str) + " listings)"
                st.plotly_chart(_hbar(g, "bed", "median", "t", hover="h", height=360), use_container_width=True)
            else:
                _section(f"{word} by type", f"Median {per} for each property type")
                g = pool.groupby("property_type", observed=True).agg(n=("price", "size"), m=("ppu", "median")).reset_index()
                g = g[g["n"] >= 3].sort_values("m", ascending=False)
                g["property_type"] = g["property_type"].astype(str)
                g["t"] = g["m"].map(fmt_short)
                g["h"] = g["property_type"] + ": " + g["m"].map(fmt_price) + " (" + g["n"].astype(str) + " listings)"
                st.plotly_chart(_hbar(g, "property_type", "m", "t", hover="h", height=360), use_container_width=True)

        a, b = st.columns(2)
        with a:  # 5 affordability curve
            _section("Affordability curve", f"Share of listings priced at or below each {word.lower()}")
            sp = np.sort(pool["price"].values)
            idx = np.linspace(0, len(sp) - 1, min(len(sp), 300)).astype(int)
            xs, ys = sp[idx], (idx + 1) / len(sp) * 100
            fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=ACCENT, width=3),
                                       hovertemplate="%{y:.0f}% of listings cost up to %{x:,.0f}<extra></extra>"))
            for q in (25, 50, 75):
                v = np.percentile(sp, q)
                fig.add_trace(go.Scatter(x=[v], y=[q], mode="markers+text", text=[f"{q}%: {fmt_short(v)}"],
                                         textposition="top left", marker=dict(size=10, color="white",
                                         line=dict(color=ACCENT, width=3)), hoverinfo="skip",
                                         textfont=dict(color=INK, size=12)))
            tv, tl = _log_ticks(np.percentile(sp, 1), np.percentile(sp, 99))
            fig.update_xaxes(type="log", tickvals=tv, ticktext=tl,
                             range=[np.log10(np.percentile(sp, 1)), np.log10(np.percentile(sp, 99))])
            fig.update_yaxes(title="% of listings", ticksuffix="%", range=[0, 100])
            st.plotly_chart(_style(fig, 360, t=20), use_container_width=True)
        with b:  # 6 ppu histogram
            _section(f"How {per} is spread", "The price of one unit of space; dashed line = median")
            pp = pool["ppu"].dropna()
            pp = pp[pp > 0]
            lq = np.log10(pp)
            lo2, hi2 = lq.quantile(.01), lq.quantile(.99)
            cnt, edges = np.histogram(lq.clip(lo2, hi2), bins=36, range=(lo2, hi2))
            mid = (edges[:-1] + edges[1:]) / 2
            hv = [f"{fmt_short(10**l)} – {fmt_short(10**h)}<br>{n:,} listings" for l, h, n in zip(edges[:-1], edges[1:], cnt)]
            fig = go.Figure(go.Bar(x=mid, y=cnt, marker=dict(color=ACCENT3, line=dict(width=0)),
                                   hovertext=hv, hoverinfo="text", width=(edges[1] - edges[0]) * 0.9))
            tv, tl = _log_ticks(10 ** lo2, 10 ** hi2)
            fig.update_xaxes(tickvals=np.log10(tv), ticktext=tl)
            fig.update_yaxes(title="Listings")
            fig.add_vline(x=np.log10(pp.median()), line_dash="dash", line_color=INK,
                          annotation_text=f"Median {fmt_short(pp.median())}", annotation_position="top")
            st.plotly_chart(_style(fig, 360, t=30), use_container_width=True)

        a, b = st.columns(2)
        with a:  # 7 size x price heatmap
            _section(f"Size vs {word.lower()}", f"How many listings fall in each size ({band_unit}) and price combination")
            if rent:
                pe = [0, 5e4, 1e5, 2e5, 5e5, 1e6, np.inf]
                pl = ["< 50k", "50k-1 Lac", "1-2 Lac", "2-5 Lac", "5-10 Lac", "10 Lac+"]
            else:
                pe = [0, 5e6, 1e7, 2e7, 5e7, 1e8, 5e8, np.inf]
                pl = ["< 50 Lac", "50 Lac-1 Cr", "1-2 Cr", "2-5 Cr", "5-10 Cr", "10-50 Cr", "50 Cr+"]
            pb = pd.cut(pool["price"], pe, labels=pl, right=False)
            ct = pd.crosstab(pool["band"], pb).reindex(index=band_labels, columns=pl).fillna(0)
            fig = _heatmap(ct.astype(float), fmt=lambda v: f"{v:,.0f}" if v else "", height=max(300, 42 * len(ct) + 110),
                           what="Listings:", log=False)
            fig.update_xaxes(title=word)
            st.plotly_chart(fig, use_container_width=True)
        with b:  # 8 busiest areas
            _section("Busiest areas", "Areas with the most listings")
            ba = pool.groupby(["city", "area"], observed=True).size().reset_index(name="n").sort_values("n", ascending=False).head(12)
            ba["name"] = ba["area"].astype(str) + (" (" + ba["city"].astype(str) + ")" if pool["city"].nunique() > 1 else "")
            ba["t"] = ba["n"].map("{:,}".format)
            ba["h"] = ba["name"] + ": " + ba["t"] + " listings"
            st.plotly_chart(_hbar(ba, "name", "n", "t", hover="h", colors=[city_color(x) for x in ba["city"]]),
                            use_container_width=True)

        a, b = st.columns(2)
        with a:  # 9 median price by size band
            _section(f"Median {word.lower()} by size", f"Typical {word.lower()} for each size band ({band_unit})")
            g = pool.groupby("band", observed=True).agg(m=("price", "median"), n=("price", "size")).reindex(band_labels)
            g = g[g["n"] >= 5]
            st.plotly_chart(_vbar(list(g.index), g["m"].values, [fmt_short(v) for v in g["m"].values],
                                  [f"{i}: median {fmt_price(m)} ({n:,} listings)" for i, m, n in zip(g.index, g["m"], g["n"])],
                                  ytitle=word), use_container_width=True)
        with b:  # 10 ppu by size band
            _section(f"Median {per} by size", "Do bigger properties cost less per unit? (bulk discount)")
            g = pool.groupby("band", observed=True).agg(m=("ppu", "median"), n=("ppu", "size")).reindex(band_labels)
            g = g[g["n"] >= 5]
            st.plotly_chart(_vbar(list(g.index), g["m"].values, [fmt_short(v) for v in g["m"].values],
                                  [f"{i}: {fmt_price(m)} {per} ({n:,} listings)" for i, m, n in zip(g.index, g["m"], g["n"])],
                                  color=ACCENT3, ytitle=f"Median {per}"), use_container_width=True)


# ======================= COMPARE CITIES =======================
def _tab_cities(tab, pool, key, kind, rent, word, per, unit, band_labels, band_unit, multi_city):
    with tab:
        if not multi_city:
            st.info("Choose **All Cities** in the filter card to compare cities.")
            return
        cs = pool.groupby("city", observed=True)["price"].agg(
            n="size", med="median", p25=lambda s: s.quantile(.25), p75=lambda s: s.quantile(.75)).reset_index()
        cs = cs[cs["n"] >= 5].sort_values("med", ascending=False)
        cs["city"] = cs["city"].astype(str)
        order = list(cs["city"])

        _section(f"Typical {word.lower()} by city",  # 1
                 "The bar shows where the middle 50% of listings sit; the dot is the median")
        fig = go.Figure()
        for _, r in cs.iterrows():
            col = city_color(r["city"])
            hv = (f"<b>{r['city']}</b><br>Median {fmt_price(r['med'])}<br>"
                  f"Middle 50%: {fmt_short(r['p25'])} – {fmt_short(r['p75'])}<br>{int(r['n']):,} listings")
            fig.add_trace(go.Scatter(x=[r["p25"], r["p75"]], y=[r["city"]] * 2, mode="lines",
                                     line=dict(color=col, width=9), hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[r["med"]], y=[r["city"]], mode="markers+text",
                                     marker=dict(color="white", size=13, line=dict(color=col, width=3)),
                                     text=[fmt_short(r["med"])], textposition="top center",
                                     textfont=dict(color=INK, size=12), hovertext=[hv], hoverinfo="text"))
        lo_x, hi_x = cs["p25"].min() * 0.7, cs["p75"].max() * 1.25
        tv, tl = _log_ticks(lo_x, hi_x)
        fig.update_xaxes(type="log", tickvals=tv, ticktext=tl, range=[np.log10(lo_x), np.log10(hi_x)])
        fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK, size=13))
        st.plotly_chart(_style(fig, max(260, 62 * len(cs) + 60), r=30), use_container_width=True)

        a, b = st.columns(2)
        with a:  # 2
            _section(f"Median {per} by city", "Fair comparison when sizes differ")
            cp = pool.groupby("city", observed=True)["ppu"].agg(["median", "size"]).reset_index()
            cp = cp[cp["size"] >= 5].sort_values("median", ascending=False)
            cp["city"] = cp["city"].astype(str)
            cp["t"] = cp["median"].map(fmt_short)
            cp["h"] = cp["city"] + ": " + cp["median"].map(fmt_price)
            st.plotly_chart(_hbar(cp, "city", "median", "t", hover="h", colors=[city_color(x) for x in cp["city"]]),
                            use_container_width=True)
        with b:  # 3 matrix
            if kind == "plots":
                _section("Price of a typical plot by size", "Median price; blank = fewer than 5 listings")
                rowser, row_order = pool["band"].astype(object), band_labels
            elif kind == "residential":
                _section("Rent by bedrooms and city", "Median monthly rent; blank = fewer than 5 listings")
                rowser = pool["bedrooms"].where(pool["bedrooms"].between(1, 6)).map(
                    lambda v: f"{int(v)} bed" if pd.notna(v) else np.nan)
                row_order = [f"{i} bed" for i in range(1, 7)]
            else:
                _section("Typical price by property type", "Median; blank = fewer than 5 listings")
                rowser = pool["property_type"].astype(str)
                row_order = list(rowser.value_counts().index)
            hm = pd.DataFrame({"row": rowser.values, "city": pool["city"].astype(str).values, "price": pool["price"].values})
            hm = hm.dropna(subset=["row"]).groupby(["row", "city"])["price"].agg(["median", "size"]).reset_index()
            z = hm[hm["size"] >= 5].pivot(index="row", columns="city", values="median")
            z = z.reindex(index=[r_ for r_ in row_order if r_ in z.index], columns=[c_ for c_ in order if c_ in z.columns])
            if z.empty:
                st.info("Not enough listings for this view.")
            else:
                st.plotly_chart(_heatmap(z), use_container_width=True)

        a, b = st.columns(2)
        with a:  # 4 market tiers
            _section("Market tiers by city", "What share of each city's listings sits in each price band")
            if rent:
                pe = [0, 1e5, 2e5, 5e5, np.inf]
                pl = ["Budget (< 1 Lac)", "Mid (1-2 Lac)", "Upper (2-5 Lac)", "Premium (5 Lac+)"]
            else:
                pe = [0, 1e7, 3e7, 1e8, np.inf]
                pl = ["Budget (< 1 Cr)", "Mid (1-3 Cr)", "Upper (3-10 Cr)", "Premium (10 Cr+)"]
            tier = pd.cut(pool["price"], pe, labels=pl, right=False)
            ct = pd.crosstab(pool["city"].astype(str), tier).reindex(index=order, columns=pl).fillna(0)
            pct = ct.div(ct.sum(axis=1), axis=0) * 100
            fig = go.Figure()
            for lab, col in zip(pl, ["#bfe5c9", "#7fcb94", "#34a853", "#0b4f26"]):
                fig.add_trace(go.Bar(y=pct.index, x=pct[lab], name=lab, orientation="h", marker=dict(color=col, line=dict(color="white", width=2)),
                                     text=[f"{v:.0f}%" if v >= 6 else "" for v in pct[lab]], textposition="inside",
                                     insidetextfont=dict(color="#0f172a" if lab.startswith(("Budget", "Mid")) else "white"),
                                     hovertemplate="%{y}: %{x:.1f}% " + lab + "<extra></extra>"))
            fig.update_layout(barmode="stack")
            fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK))
            fig.update_xaxes(ticksuffix="%", range=[0, 100])
            fig = _style(fig, max(280, 48 * len(pct) + 90))
            fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.12, x=0))
            st.plotly_chart(fig, use_container_width=True)
        with b:  # 5 size mix by city
            _section("Size mix by city", f"Share of each city's listings in each size band ({band_unit})")
            ct = pd.crosstab(pool["city"].astype(str), pool["band"]).reindex(index=order, columns=band_labels).fillna(0)
            pct = ct.div(ct.sum(axis=1), axis=0) * 100
            st.plotly_chart(_heatmap(pct, fmt=lambda v: f"{v:.0f}%" if v >= 1 else "", what="Share:", log=False),
                            use_container_width=True)

        a, b = st.columns(2)
        with a:  # 6 premium share
            _section("Share of premium listings", f"Share of each city's listings priced above the overall top 25% ({fmt_short(pool['price'].quantile(.75))})")
            thr = pool["price"].quantile(.75)
            ps = pool.groupby(pool["city"].astype(str))["price"].agg(share=lambda s: (s > thr).mean() * 100, n="size").reset_index()
            ps = ps[ps["n"] >= 5].sort_values("share", ascending=False)
            ps["t"] = ps["share"].map(lambda v: f"{v:.0f}%")
            ps["h"] = ps["city"] + ": " + ps["t"] + " premium (" + ps["n"].astype(str) + " listings)"
            st.plotly_chart(_hbar(ps, "city", "share", "t", hover="h", colors=[city_color(x) for x in ps["city"]]),
                            use_container_width=True)
        with b:  # 7 mix
            tcount = pool["property_type"].astype(str).nunique()
            if tcount > 1:
                _section("What each city sells", "Listings by property type and city")
                ct = pd.crosstab(pool["property_type"].astype(str), pool["city"].astype(str))
                ct = ct.reindex(columns=[c_ for c_ in order if c_ in ct.columns])
                ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index[:8]]
                st.plotly_chart(_heatmap(ct.astype(float), fmt=lambda v: f"{v:,.0f}" if v else "", what="Listings:", log=True),
                                use_container_width=True)
            else:
                _section("Typical size by city", f"Median size of a listing ({unit})")
                sz = pool.groupby(pool["city"].astype(str))["size_u"].agg(["median", "size"]).reset_index()
                sz = sz[sz["size"] >= 5].sort_values("median", ascending=False)
                sz["t"] = sz["median"].map(lambda v: f"{v:,.1f}" if v < 100 else f"{v:,.0f}")
                sz["h"] = sz["city"] + ": " + sz["t"] + " " + unit + " (" + sz["size"].astype(str) + " listings)"
                st.plotly_chart(_hbar(sz, "city", "median", "t", hover="h",
                                      colors=[city_color(x) for x in sz["city"]]), use_container_width=True)

        _section(f"Spread of {per} within each city",  # 8
                 "Box = middle 50%, line = median. A tall box means prices vary a lot inside that city")
        bx = pool[pool["city"].astype(str).isin(order)].dropna(subset=["ppu"])
        fig = go.Figure()
        for cname in order:
            v = bx.loc[bx["city"].astype(str) == cname, "ppu"]
            fig.add_trace(go.Box(y=v, name=cname, marker_color=city_color(cname), boxpoints=False,
                                 line=dict(width=1.6), fillcolor="rgba(0,0,0,0)"))
        q1, q99 = bx["ppu"].quantile(.01), bx["ppu"].quantile(.99)
        tv, tl = _log_ticks(q1, q99)
        fig.update_yaxes(type="log", tickvals=tv, ticktext=tl, range=[np.log10(q1), np.log10(q99)])
        fig.update_xaxes(tickfont=dict(color=INK))
        st.plotly_chart(_style(fig, 400), use_container_width=True)


# ======================= AREAS =======================
def _tab_areas(tab, pool, key, rent, word, per, unit, multi_city, k):
    with tab:
        g = pool.groupby(["city", "area"], observed=True).agg(
            n=("price", "size"), med=("price", "median"), ppu=("ppu", "median"),
            q1=("price", lambda s: s.quantile(.25)), q3=("price", lambda s: s.quantile(.75))).reset_index()
        g["area"] = g["area"].astype(str)
        g["city"] = g["city"].astype(str)
        g["name"] = g["area"] + (" (" + g["city"] + ")" if multi_city else "")
        c1, c2 = st.columns([1, 2])
        min_n = c1.slider("Minimum listings per area", 3, 100, 15, key=k("minn"))
        c2.caption("Areas with only a few listings are hidden because their median is not reliable.")
        gg = g[g["n"] >= min_n]
        if len(gg) < 2:
            st.info("Very few areas have that many listings under the current filters. Lower the minimum above.")
            return
        _section("Market map", f"Box size = number of listings. Colour = median {per} (darker = more expensive)")  # 1
        tm = gg.sort_values("n", ascending=False).head(50).copy()
        tm["ppu_t"] = tm["ppu"].map(fmt_short)
        tm["med_t"] = tm["med"].map(fmt_price)
        path = [px.Constant("All"), "city", "area"] if multi_city else [px.Constant("All"), "area"]
        fig = px.treemap(tm, path=path, values="n", color="ppu", color_continuous_scale=GREENS,
                         range_color=(tm["ppu"].quantile(.05), tm["ppu"].quantile(.95)),
                         custom_data=["ppu_t", "med_t", "n"])
        fig.update_traces(texttemplate="<b>%{label}</b><br>%{customdata[0]}", textfont=dict(size=13),
                          hovertemplate="<b>%{label}</b><br>%{customdata[2]} listings<br>"
                                        "Median " + word.lower() + ": %{customdata[1]}<br>"
                                        "Median " + per + ": %{customdata[0]}<extra></extra>",
                          marker=dict(line=dict(width=2, color="white")), root_color="#ffffff")
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(_style(fig, 520, t=0), use_container_width=True)

        top = gg.sort_values("ppu", ascending=False).head(10).copy()
        low = gg.sort_values("ppu").head(10).copy()
        for d in (top, low):
            d["t"] = d["ppu"].map(fmt_short)
            d["h"] = d["name"] + ": " + d["ppu"].map(fmt_price) + " " + per + " (" + d["n"].astype(str) + " listings)"
        a, b = st.columns(2)
        with a:  # 2
            _section(f"Most expensive areas ({per})")
            st.plotly_chart(_hbar(top, "name", "ppu", "t", hover="h", color=ACCENT), use_container_width=True)
        with b:  # 3
            _section(f"Most affordable areas ({per})")
            st.plotly_chart(_hbar(low, "name", "ppu", "t", hover="h", color=ACCENT3), use_container_width=True)

        a, b = st.columns(2)
        with a:  # 4 most expensive by absolute
            _section(f"Highest median {word.lower()}", "Areas where the typical listing costs the most")
            t2 = gg.sort_values("med", ascending=False).head(10).copy()
            t2["t"] = t2["med"].map(fmt_short)
            t2["h"] = t2["name"] + ": " + t2["med"].map(fmt_price) + " (" + t2["n"].astype(str) + " listings)"
            st.plotly_chart(_hbar(t2, "name", "med", "t", hover="h", color="#16803c"), use_container_width=True)
        with b:  # 5 most varied
            _section("Most varied areas", "Areas where prices differ the most from one listing to the next")
            gv = gg.copy()
            gv["var"] = (gv["q3"] - gv["q1"]) / gv["med"] * 100
            gv = gv.sort_values("var", ascending=False).head(10)
            gv["t"] = gv["var"].map(lambda v: f"{v:.0f}%")
            gv["h"] = (gv["name"] + ": middle 50% from " + gv["q1"].map(fmt_short) + " to " + gv["q3"].map(fmt_short)
                       + " (median " + gv["med"].map(fmt_short) + ")")
            st.plotly_chart(_hbar(gv, "name", "var", "t", hover="h", color="#f2a600"), use_container_width=True)

        a, b = st.columns(2)
        with a:  # 6 busiest areas by city share? -> Steady/cheapest to enter: lowest median price
            _section(f"Cheapest areas to get into", f"Lowest median {word.lower()}")
            t3 = gg.sort_values("med").head(10).copy()
            t3["t"] = t3["med"].map(fmt_short)
            t3["h"] = t3["name"] + ": " + t3["med"].map(fmt_price) + " (" + t3["n"].astype(str) + " listings)"
            st.plotly_chart(_hbar(t3, "name", "med", "t", hover="h", color=ACCENT3), use_container_width=True)
        with b:  # 7 mix in top areas
            topn = gg.sort_values("n", ascending=False).head(8)["name"].tolist()
            tmp = pool.copy()
            tmp["name"] = tmp["area"].astype(str) + (" (" + tmp["city"].astype(str) + ")" if multi_city else "")
            tmp = tmp[tmp["name"].isin(topn)]
            multi_type = tmp["property_type"].astype(str).nunique() > 1
            if multi_type:
                _section("What the biggest areas offer", "Mix of property types in the 8 busiest areas")
                ct = pd.crosstab(tmp["name"], tmp["property_type"].astype(str)).reindex(topn)
            else:
                _section("Sizes in the biggest areas", "Mix of sizes in the 8 busiest areas")
                ct = pd.crosstab(tmp["name"], tmp["band"].astype(str)).reindex(topn)
                ct = ct[[c_ for c_ in tmp["band"].cat.categories if c_ in ct.columns]]
            pct = ct.div(ct.sum(axis=1), axis=0) * 100
            cols = ["#0b4f26", "#16803c", "#34a853", "#7fcb94", "#bfe5c9", "#ecf8ef", "#f4fbf6", "#ffffff"]
            order_cols = list(ct.sum().sort_values(ascending=False).index[:6]) if multi_type else list(ct.columns)
            fig = go.Figure()
            for i, tname in enumerate(order_cols):
                fig.add_trace(go.Bar(y=pct.index, x=pct[tname], name=tname, orientation="h",
                                     marker=dict(color=cols[i % len(cols)], line=dict(color="#e2e8f0", width=1)),
                                     hovertemplate="%{y}: %{x:.0f}% " + str(tname) + "<extra></extra>"))
            fig.update_layout(barmode="stack")
            fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK))
            fig.update_xaxes(ticksuffix="%", range=[0, 100])
            fig = _style(fig, 380)
            fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.15, x=0))
            st.plotly_chart(fig, use_container_width=True)

        # 8 sub-area drill-down
        _section("Look inside an area", "Pick an area to see its sub-areas / blocks")
        pick = st.selectbox("Area", gg.sort_values("n", ascending=False)["name"].tolist(), key=k("drill"))
        prow = gg[gg["name"] == pick].iloc[0]
        sub = pool[(pool["area"].astype(str) == prow["area"]) & (pool["city"].astype(str) == prow["city"])]
        sg = sub.groupby("sub_area", observed=True).agg(n=("price", "size"), med=("price", "median"), ppu=("ppu", "median")).reset_index()
        sg = sg[sg["n"] >= 3].sort_values("n", ascending=False).head(14)
        if sg.empty:
            st.info("This area has no sub-areas with enough listings.")
        else:
            sg["sub_area"] = sg["sub_area"].astype(str)
            sg["t"] = sg["ppu"].map(fmt_short)
            sg["h"] = (sg["sub_area"] + ": " + sg["n"].astype(str) + " listings, median " + sg["med"].map(fmt_price)
                       + ", " + sg["ppu"].map(fmt_price) + " " + per)
            a, b = st.columns(2)
            with a:
                st.caption(f"Median {per} by sub-area in {pick}")
                st.plotly_chart(_hbar(sg, "sub_area", "ppu", "t", hover="h", color=ACCENT), use_container_width=True)
            with b:
                st.caption("Number of listings by sub-area")
                sg["nt"] = sg["n"].map("{:,}".format)
                st.plotly_chart(_hbar(sg, "sub_area", "n", "nt", hover="h", color="#34a853"), use_container_width=True)


# ======================= DEALS =======================
def _tab_deals(tab, pool, key, rent, word, per, multi_city, k):
    with tab:
        _section("Listings priced far from their area's usual level",
                 f"Compared with other {'rentals' if rent else 'listings'} of the same type, in the same area, by {per}")
        d = pool.dropna(subset=["ppu"]).copy()
        d["_c"] = d["city"].astype(str)
        d["_a"] = d["area"].astype(str)
        d["_t"] = d["property_type"].astype(str)
        # compare like with like: only ads whose size is close to the typical size in that area/type,
        # so a mistyped size (e.g. a flat of 600,000 sq ft) cannot look like a bargain
        sz = d.groupby(["_c", "_a", "_t"])["size_u"].transform("median")
        d = d[(d["size_u"] >= sz * 0.5) & (d["size_u"] <= sz * 2)]
        grp = d.groupby(["_c", "_a", "_t"])["ppu"].agg(a_med="median", a_n="size").reset_index()
        d = d.merge(grp, on=["_c", "_a", "_t"])
        d = d[d["a_n"] >= 15]
        d["below"] = (1 - d["ppu"] / d["a_med"]) * 100
        if d.empty:
            st.info("Not enough listings per area to compare under the current filters.")
            return
        thr = st.slider("How far from the area median (%)", 20, 80, 40, 5, key=k("thr"))
        cheap = d[d["below"] >= thr].sort_values("below", ascending=False)
        dear = d[d["below"] <= -thr].sort_values("below")

        c = st.columns(4)
        c[0].metric("Much cheaper than area", f"{len(cheap):,}")
        c[1].metric("Much pricier than area", f"{len(dear):,}")
        c[2].metric("Typical discount", f"{cheap['below'].median():.0f}%" if len(cheap) else "-")
        c[3].metric("Areas compared", f"{d[['_c', '_a']].drop_duplicates().shape[0]:,}")

        a, b = st.columns(2)
        with a:  # distribution
            _section("How far listings are from their area median", "Most sit near 0%. Left = cheaper, right = pricier")
            diff = (-d["below"]).clip(-100, 150)
            cnt, edges = np.histogram(diff, bins=40, range=(-100, 150))
            mid = (edges[:-1] + edges[1:]) / 2
            cols = [ACCENT3 if m < -thr else ("#f47230" if m > thr else "#9ca3af") for m in mid]
            fig = go.Figure(go.Bar(x=mid, y=cnt, marker=dict(color=cols, line=dict(width=0)),
                                   hovertext=[f"{l:.0f}% to {h:.0f}%: {n:,} listings" for l, h, n in zip(edges[:-1], edges[1:], cnt)],
                                   hoverinfo="text"))
            fig.update_xaxes(ticksuffix="%", title="Price vs area median")
            fig.update_yaxes(title="Listings")
            st.plotly_chart(_style(fig, 340, t=10), use_container_width=True)
        with b:
            _section("Where cheap listings are", "Areas with the most listings far below their area")
            if cheap.empty:
                st.info("No listings that far below. Lower the percentage above.")
            else:
                ba = cheap.groupby(["_c", "_a"]).size().sort_values(ascending=False).head(10).reset_index(name="n")
                ba["name"] = ba["_a"] + (" (" + ba["_c"] + ")" if multi_city else "")
                ba["t"] = ba["n"].map("{:,}".format)
                st.plotly_chart(_hbar(ba, "name", "n", "t", color=ACCENT3, height=340), use_container_width=True)

        a, b = st.columns(2)
        with a:
            _section("Cheap listings by city")
            if len(cheap):
                bc = cheap.groupby("_c").size().sort_values(ascending=False).reset_index(name="n")
                bc["t"] = bc["n"].map("{:,}".format)
                st.plotly_chart(_hbar(bc, "_c", "n", "t", colors=[city_color(x) for x in bc["_c"]]), use_container_width=True)
        with b:
            _section("Pricey listings by city")
            if len(dear):
                bc = dear.groupby("_c").size().sort_values(ascending=False).reset_index(name="n")
                bc["t"] = bc["n"].map("{:,}".format)
                st.plotly_chart(_hbar(bc, "_c", "n", "t", colors=[city_color(x) for x in bc["_c"]]), use_container_width=True)

        def _table(src, label):
            out = src.head(300)
            tbl = pd.DataFrame({
                "City": out["_c"], "Area": out["_a"], "Type": out["_t"], word: out["price"].map(fmt_price),
                "Size": out["area_raw"], f"Area median {per}": out["a_med"].map(fmt_price),
                f"This listing {per}": out["ppu"].map(fmt_price), label: out["below"].abs().map(lambda v: f"{v:.0f}%"),
                "Title": out["title"], "Link": out["url"]})
            st.dataframe(tbl, use_container_width=True, hide_index=True, height=420,
                         column_config={"Link": st.column_config.LinkColumn("Link", display_text="Open")})

        _section("Cheapest compared with their area")
        if len(cheap):
            _table(cheap, "Cheaper by")
        _section("Priciest compared with their area")
        if len(dear):
            _table(dear, "Pricier by")
        st.caption("A very low or high price can also mean a wrong size or price typed by the advertiser, or a different "
                   "kind of property. Only listings of a similar size to the rest of their area are compared. "
                   "Open the listing to check before relying on it.")


# ======================= TRENDS =======================
def _trend_charts(trend, category, word, per, tkey, color_by_city=True):
    t = trend[trend["category"] == category]
    dates = sorted(t["date"].unique())
    if len(dates) < 2:
        st.info(f"📅 History starts on **{dates[0] if dates else 'the next update'}**. "
                "Each weekly update adds one point, so the first trend lines appear after the next update "
                "(and get more useful every week).")
        if dates:
            snap = t[(t["level"] == "city") & (t["date"] == dates[0])].sort_values("n", ascending=False)
            if not snap.empty:
                st.markdown("**Baseline saved on " + str(dates[0]) + "**")
                st.dataframe(pd.DataFrame({"City": snap["city"], "Listings": snap["n"].astype(int),
                                           f"Median {word.lower()}": snap["median_price"].map(fmt_price),
                                           "Median per sq ft": snap["median_ppsqft"].map(fmt_short)}),
                             use_container_width=True, hide_index=True)
        return False
    cty = t[t["level"] == "city"]
    a, b = st.columns(2)
    with a:
        _section(f"Median {word.lower()} over time", "One line per city")
        fig = go.Figure()
        for c_, d in cty.groupby("city"):
            d = d.sort_values("date")
            fig.add_trace(go.Scatter(x=d["date"], y=d["median_price"], mode="lines+markers", name=c_,
                                     line=dict(color=city_color(c_), width=2.5),
                                     hovertemplate=c_ + " %{x}: %{y:,.0f}<extra></extra>"))
        fig.update_yaxes(title=word)
        fig.update_xaxes(tickformat="%d %b")
        fig = _style(fig, 360)
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.15, x=0))
        st.plotly_chart(fig, use_container_width=True)
    with b:
        _section("Number of listings over time", "How much supply is on the market")
        fig = go.Figure()
        for c_, d in cty.groupby("city"):
            d = d.sort_values("date")
            fig.add_trace(go.Scatter(x=d["date"], y=d["n"], mode="lines+markers", name=c_,
                                     line=dict(color=city_color(c_), width=2.5),
                                     hovertemplate=c_ + " %{x}: %{y:,.0f}<extra></extra>"))
        fig.update_yaxes(title="Listings")
        fig.update_xaxes(tickformat="%d %b")
        fig = _style(fig, 360)
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.15, x=0))
        st.plotly_chart(fig, use_container_width=True)
    _section("Change since the first record", "Percentage change in the median price per sq ft, by city")
    first, last = dates[0], dates[-1]
    f_ = cty[cty["date"] == first].set_index("city")["median_ppsqft"]
    l_ = cty[cty["date"] == last].set_index("city")["median_ppsqft"]
    ch = ((l_ / f_ - 1) * 100).dropna().sort_values(ascending=False).reset_index()
    ch.columns = ["city", "pct"]
    ch["t"] = ch["pct"].map(lambda v: f"{v:+.1f}%")
    ch["h"] = ch["city"] + ": " + ch["t"] + f" ({first} to {last})"
    st.plotly_chart(_hbar(ch, "city", "pct", "t", hover="h", colors=[("#16a34a" if v >= 0 else "#ec4647") for v in ch["pct"]]),
                    use_container_width=True)
    _section("Look at one area over time")
    ar = t[t["level"] == "area"]
    names = ar.groupby(["city", "area"])["n"].max().sort_values(ascending=False).head(60).reset_index()
    names["name"] = names["area"] + " (" + names["city"] + ")"
    pick = st.selectbox("Area", names["name"].tolist(), key=tkey + "_atrend")
    row = names[names["name"] == pick].iloc[0]
    d = ar[(ar["city"] == row["city"]) & (ar["area"] == row["area"])].sort_values("date")
    fig = go.Figure(go.Scatter(x=d["date"], y=d["median_price"], mode="lines+markers", line=dict(color=ACCENT, width=3),
                               hovertemplate="%{x}: %{y:,.0f}<extra></extra>"))
    fig.update_yaxes(title=f"Median {word.lower()}")
    fig.update_xaxes(tickformat="%d %b")
    st.plotly_chart(_style(fig, 320), use_container_width=True)
    return True


def _tab_trends(tab, key, rent, word, per, pool):
    with tab:
        trend, changes = _load_trend()
        if trend.empty:
            st.info("No weekly history has been saved yet.")
            return
        _trend_charts(trend, key, word, per, key)
        # price changes of individual ads
        ch = changes[changes["category"] == key] if not changes.empty else changes
        _section("Asking-price changes", "Ads whose price was changed by the advertiser between updates")
        if ch is None or ch.empty:
            st.info("No price changes recorded yet. They appear after the next update.")
        else:
            ch = ch[ch["listing_id"].isin(set(pool["listing_id"].astype(str)))].copy()
            ch["pct"] = (ch["new_price"] / ch["old_price"] - 1) * 100
            c = st.columns(3)
            c[0].metric("Ads with a price change", f"{len(ch):,}")
            c[1].metric("Price cut", f"{(ch['pct'] < 0).sum():,}")
            c[2].metric("Price raised", f"{(ch['pct'] > 0).sum():,}")
            if len(ch):
                cnt, edges = np.histogram(ch["pct"].clip(-50, 50), bins=40, range=(-50, 50))
                mid = (edges[:-1] + edges[1:]) / 2
                fig = go.Figure(go.Bar(x=mid, y=cnt, marker=dict(color=[ACCENT3 if m < 0 else "#f47230" for m in mid]),
                                       hovertext=[f"{l:.0f}% to {h:.0f}%: {n:,} ads" for l, h, n in zip(edges[:-1], edges[1:], cnt)],
                                       hoverinfo="text"))
                fig.update_xaxes(ticksuffix="%", title="Change in asking price")
                st.plotly_chart(_style(fig, 300), use_container_width=True)
                out = ch.sort_values("pct").head(300)
                tbl = pd.DataFrame({"Date": out["date"], "City": out["city"], "Area": out["area"],
                                    "Old": out["old_price"].map(fmt_price), "New": out["new_price"].map(fmt_price),
                                    "Change": out["pct"].map(lambda v: f"{v:+.1f}%"), "Link": out["url"]})
                st.dataframe(tbl, use_container_width=True, hide_index=True, height=360,
                             column_config={"Link": st.column_config.LinkColumn("Link", display_text="Open")})
        # turnover from first_seen / last_seen
        fs = pd.to_datetime(pool["first_seen"], errors="coerce").dt.date.value_counts().sort_index()
        if len(fs) >= 2:
            _section("New listings per update")
            fig = go.Figure(go.Bar(x=fs.index, y=fs.values, marker=dict(color=ACCENT, line=dict(width=0)),
                                   hovertemplate="%{x}: %{y:,} new listings<extra></extra>"))
            st.plotly_chart(_style(fig, 260), use_container_width=True)


def render_homes_trend():
    """'Weekly Trend' page for the Homes market (our own weekly medians)."""
    st.markdown(_CSS, unsafe_allow_html=True)
    st.header("📈 Weekly Trend (our own data)")
    st.caption("Medians of the live listings we collect each week. Zameen's own price-trend data stopped being "
               "available, so this is built from our weekly updates and gets better every week.")
    trend, _ = _load_trend()
    if trend.empty:
        st.info("No weekly history has been saved yet.")
        return
    _trend_charts(trend, "homes_sale", "Price", "per sq ft", "homes")


# ======================= RENTAL YIELD =======================
def _tab_yield(tab, pool, home_type, multi_city, k):
    with tab:
        ref = _homes_ref()
        if ref.empty:
            st.info("Sale prices are not available, so rental yield cannot be calculated.")
            return
        _section("Rental yield", "Yearly rent as a share of the price to buy, area by area "
                                 f"(rent of {home_type.lower()}s here vs. {home_type.lower()}s for sale in the Homes data)")
        r = pool.dropna(subset=["ppu"]).copy()
        r["rent_ppsqft"] = r["price"] / r["area_sqft"]
        r["city_s"] = r["city"].astype(str)
        r["ka"] = r["area"].map(_norm)
        r["ks"] = r["sub_area"].map(_norm)
        rf = ref[ref["type"] == home_type]
        sub = rf[rf["level"] == "sub"].set_index(["city", "key"])
        arr = rf[rf["level"] == "area"].set_index(["city", "key"])
        rows = []
        for (c_, a_), d in r.groupby(["city_s", "area"], observed=True):
            if len(d) < 8:
                continue
            ka = _norm(a_)
            hit = None
            for kk in [x for x in d["ks"].value_counts().index[:1]] + [ka]:
                for tbl in (sub, arr):
                    if (c_, kk) in tbl.index:
                        hit = tbl.loc[(c_, kk)]
                        break
                if hit is not None:
                    break
            if hit is None or hit["n"] < 8 or len(d) < 8:
                continue
            ppsqft_sale = float(hit["ppsqft"])
            rent_pp = float(d["rent_ppsqft"].median())
            rows.append({"city": c_, "area": str(a_), "n_rent": len(d), "n_sale": int(hit["n"]),
                         "rent_ppsqft": rent_pp, "sale_ppsqft": ppsqft_sale,
                         "yield": rent_pp * 12 / ppsqft_sale * 100,
                         "rent": float(d["price"].median()), "sale": float(hit["price"])})
        y = pd.DataFrame(rows)
        if y.empty:
            st.info("Not enough matching areas (need 8+ rentals and 8+ sale listings) under the current filters.")
            return
        y = y[(y["yield"] > 0.5) & (y["yield"] < 20)]
        y["name"] = y["area"] + (" (" + y["city"] + ")" if multi_city else "")
        y["payback"] = 100 / y["yield"]
        c = st.columns(4)
        c[0].metric("Areas compared", f"{len(y):,}")
        w = (y["yield"] * y["n_rent"]).sum() / y["n_rent"].sum()
        c[1].metric("Typical yield", f"{w:.1f}% a year")
        c[2].metric("Highest area yield", f"{y['yield'].max():.1f}%")
        c[3].metric("Typical payback", f"{100 / w:.0f} years")
        st.markdown(f"<div class='insight'>Yield = (monthly rent × 12) ÷ price to buy, using the median per sq ft in each "
                    f"area. A yield of <b>{w:.1f}%</b> means the rent pays back the purchase price in about "
                    f"<b>{100/w:.0f} years</b> (before costs, vacancy and price changes). "
                    f"Highest: <b>{y.loc[y['yield'].idxmax(), 'name']}</b>.</div>", unsafe_allow_html=True)

        a, b = st.columns(2)
        with a:
            _section("Yield by city", "Typical yield in each city's matched areas")
            yc = y.groupby("city").apply(lambda d: (d["yield"] * d["n_rent"]).sum() / d["n_rent"].sum(), include_groups=False).reset_index(name="y")
            yc = yc.sort_values("y", ascending=False)
            yc["t"] = yc["y"].map(lambda v: f"{v:.1f}%")
            st.plotly_chart(_hbar(yc, "city", "y", "t", colors=[city_color(x) for x in yc["city"]]), use_container_width=True)
        with b:
            _section("Best and worst areas", "Highest and lowest yield (areas with enough listings)")
            top = pd.concat([y.sort_values("yield", ascending=False).head(7), y.sort_values("yield").head(7)]).drop_duplicates("name")
            top = top.sort_values("yield", ascending=False)
            top["t"] = top["yield"].map(lambda v: f"{v:.1f}%")
            top["h"] = (top["name"] + ": " + top["t"] + " a year, payback " + top["payback"].map(lambda v: f"{v:.0f}") + " years<br>"
                        "Median rent " + top["rent"].map(fmt_price) + " | median price " + top["sale"].map(fmt_price))
            st.plotly_chart(_hbar(top, "name", "yield", "t", hover="h",
                                  colors=[("#16a34a" if v >= w else "#ec4647") for v in top["yield"]]),
                            use_container_width=True)
        _section("Rent vs price to buy, area by area", "Each dot is an area. Dots above the lines pay more rent for the money")
        fig = go.Figure()
        xs = np.array([y["sale_ppsqft"].min() * 0.8, y["sale_ppsqft"].max() * 1.2])
        for pct, dash in ((3, "dot"), (5, "dash"), (8, "solid")):
            fig.add_trace(go.Scatter(x=xs, y=xs * pct / 100 / 12, mode="lines", line=dict(color="#cbd5e1", width=1.5, dash=dash),
                                     hoverinfo="skip"))
            fig.add_annotation(x=np.log10(xs[1]), y=np.log10(xs[1] * pct / 100 / 12), text=f"{pct}%", showarrow=False,
                               xanchor="left", font=dict(color=INK2, size=11))
        hv = (y["name"] + "<br>Yield " + y["yield"].map(lambda v: f"{v:.1f}%") + "<br>Sale " + y["sale_ppsqft"].map(lambda v: f"{v:,.0f}")
              + " per sq ft<br>Rent " + y["rent_ppsqft"].map(lambda v: f"{v:,.1f}") + " per sq ft a month")
        fig.add_trace(go.Scatter(x=y["sale_ppsqft"], y=y["rent_ppsqft"], mode="markers", hovertext=hv, hoverinfo="text",
                                 marker=dict(size=np.clip(np.sqrt(y["n_rent"]) * 3, 8, 34), color=y["yield"],
                                             colorscale=GREENS, cmin=y["yield"].quantile(.05), cmax=y["yield"].quantile(.95),
                                             line=dict(color="#14532d", width=1), opacity=.9)))
        xt, xl = _log_ticks(y["sale_ppsqft"].min() * 0.8, y["sale_ppsqft"].max() * 1.2)
        yt, yl = _log_ticks(y["rent_ppsqft"].min() * 0.8, y["rent_ppsqft"].max() * 1.2)
        fig.update_xaxes(type="log", title="Price to buy per sq ft (median)", tickvals=xt, ticktext=xl)
        fig.update_yaxes(type="log", title="Monthly rent per sq ft (median)", tickvals=yt, ticktext=yl)
        st.plotly_chart(_style(fig, 440, r=40, t=10), use_container_width=True)
        _section("All areas")
        tbl = pd.DataFrame({"City": y["city"], "Area": y["area"], "Yield": y["yield"].map(lambda v: f"{v:.1f}%"),
                            "Payback (years)": y["payback"].map(lambda v: f"{v:.0f}"),
                            "Median rent / month": y["rent"].map(fmt_price), "Median price to buy": y["sale"].map(fmt_price),
                            "Rentals": y["n_rent"], "For sale": y["n_sale"]}).iloc[y["yield"].argsort()[::-1]]
        st.dataframe(tbl, use_container_width=True, hide_index=True, height=380)
        st.caption("Asking rents and asking prices from Zameen.com. Areas are matched by name between the rent and sale "
                   "data, so a few may not match. Treat yields as a guide to compare areas, not a promise of return.")


# ======================= BROWSE =======================
def _tab_browse(tab, pool, word, k, segment):
    with tab:
        c1, c2 = st.columns([2, 1])
        q = c1.text_input("Search title, area or location", key=k("q"))
        sort = c2.selectbox("Sort by", ["Newest first", f"{word}: low to high", f"{word}: high to low",
                                        "Size: large to small"], key=k("sort"))
        v = pool
        if q:
            hay = (v["title"].fillna("").str.lower() + " " + v["area"].astype(str).str.lower()
                   + " " + v["sub_area"].astype(str).str.lower())
            v = v[hay.str.contains(q.lower(), regex=False)]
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
            "Type": out["property_type"].astype(str), word: out["price"].map(fmt_price), "Size": out["area_raw"],
            "Beds": out["bedrooms"], "Baths": out["bathrooms"], "Title": out["title"],
            "First seen": out["first_seen"], "Link": out["url"]})
        st.dataframe(tbl, use_container_width=True, hide_index=True, height=520,
                     column_config={"Link": st.column_config.LinkColumn("Link", display_text="Open")})
        dl = v.head(50000)[["city", "area", "sub_area", "property_type", "price", "area_raw", "bedrooms", "bathrooms",
                            "title", "first_seen", "url"]].copy()
        for c_ in ("city", "area", "sub_area", "property_type"):
            dl[c_] = dl[c_].astype(str)
        st.download_button(f"⬇️ Download these {min(len(v), 50000):,} listings (CSV)", dl.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"{segment.lower().replace(' ', '_')}_listings.csv", mime="text/csv",
                           key=k("download"))
