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
import plotly.graph_objects as go

ACCENT = "#16a34a"        # brand green: single-series bars
ACCENT3 = "#3b82f6"
INK = "#0f172a"
INK2 = "#64748b"
GRID = "#e2e8f0"
TEMPLATE = "plotly_white"
MARLA_SQFT = 272.25
GREENS = ["#ecf8ef", "#bfe5c9", "#7fcb94", "#34a853", "#16803c", "#0b4f26"]

# One colour per city, fixed (colour follows the entity, never its rank).
CITY_COLORS = {"Lahore": "#257de0", "Karachi": "#f47230", "Islamabad": "#00b894", "Faisalabad": "#f2a600",
               "Multan": "#ee7fac", "Peshawar": "#008a17", "Quetta": "#6a4ce2", "Sialkot": "#ec4647"}
OTHER_COLOR = "#9ca3af"

SEGMENTS = {
    "Plots for Sale":      dict(key="plots_sale",      rent=False, kind="plots",       icon="🏞️"),
    "Commercial for Sale": dict(key="commercial_sale", rent=False, kind="commercial",  icon="🏢"),
    "Rent - Houses":       dict(key="rent_houses",     rent=True,  kind="residential", icon="🏠"),
    "Rent - Flats":        dict(key="rent_flats",      rent=True,  kind="residential", icon="🏬"),
    "Rent - Commercial":   dict(key="rent_commercial", rent=True,  kind="commercial",  icon="🏪"),
}
COLS = ["listing_id", "url", "city", "property_type", "title", "price", "area_sqft", "area_raw",
        "bedrooms", "bathrooms", "area", "sub_area", "first_seen", "last_seen", "is_live"]
UNITS = {"Sq. Ft.": 1.0, "Marla": MARLA_SQFT, "Sq. Yd.": 9.0}


# ---------------------------------------------------------------------------
# formatting + chart helpers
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


def _g(x, nd=2):
    t = f"{x:.{nd}f}"
    return t.rstrip("0").rstrip(".") if "." in t else t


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


def _section(title, sub=None):
    st.markdown(f"<div class='seg-title'>{title}</div>" + (f"<div class='seg-sub'>{sub}</div>" if sub else ""),
                unsafe_allow_html=True)


@st.cache_resource(max_entries=2, show_spinner="Loading data...")
def _load(key):
    f = f"zameen_cat_{key}.parquet"
    if not os.path.exists(f):
        return None
    df = pd.read_parquet(f)
    df = df[[c for c in COLS if c in df.columns]].copy()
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
    return [float(v) for v in np.unique(np.quantile(s, np.linspace(0, 1, n + 1)))]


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
        opts = _quantile_options(pool["price"])
        if len(opts) > 2:
            lo, hi = r2[0].select_slider(word, options=opts, value=(opts[0], opts[-1]),
                                         format_func=fmt_short, key=k("price"))
            pool = pool[(pool["price"] >= lo) & (pool["price"] <= hi)]
        sopts = _quantile_options(pool["area_sqft"])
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
        foot = st.columns([4, 1])
        foot[0].markdown(f"**{len(pool):,}** of {len(df):,} listings match")
        foot[1].button("Reset filters", on_click=_reset, key=k("reset"))
    if pool.empty:
        st.warning("No listings match these filters. Try widening the price or size range.")
        st.stop()

    pool = pool.copy()
    per = f"{'rent ' if rent else ''}per {unit}"
    pool["ppu"] = pool["price"] / pool["area_sqft"] * UNITS[unit]
    pool["size_u"] = pool["area_sqft"] / UNITS[unit]
    multi_city = pool["city"].nunique() > 1

    tabs = st.tabs(["📊 Overview", "🏙️ Compare Cities", "🗺️ Areas", "💸 Deals", "🔍 Browse Listings"])

    # ======================= OVERVIEW =======================
    with tabs[0]:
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
        with a:
            _section("Where the listings are", "Number of listings per city")
            cc = pool["city"].value_counts().reset_index()
            cc.columns = ["city", "n"]
            cc["city"] = cc["city"].astype(str)
            cc["t"] = cc["n"].map("{:,}".format)
            share = (cc["n"] / cc["n"].sum() * 100).round(1).astype(str) + "% of listings"
            cc["h"] = cc["city"] + ": " + cc["t"] + " (" + share + ")"
            st.plotly_chart(_hbar(cc, "city", "n", "t", colors=[city_color(x) for x in cc["city"]], hover="h"),
                            use_container_width=True)
        with b:
            tt = pool["property_type"].astype(str).value_counts().reset_index()
            tt.columns = ["type", "n"]
            if len(tt) > 1:
                _section("What type", "Share of listings by property type")
                tt["pct"] = tt["n"] / tt["n"].sum() * 100
                tt["t"] = tt["pct"].map(lambda v: f"{v:.1f}%" if v >= 0.1 else "<0.1%")
                tt["h"] = tt["type"] + ": " + tt["n"].map("{:,}".format) + " listings"
                st.plotly_chart(_hbar(tt, "type", "pct", "t", hover="h", color="#34a853"), use_container_width=True)
            else:
                _section("Typical sizes", "How many listings in each size band (sq ft)")
                edges = [0, 500, 1000, 1500, 2500, 5000, np.inf]
                labels = ["< 500", "500-1,000", "1,000-1,500", "1,500-2,500", "2,500-5,000", "5,000+"]
                bb = pd.cut(pool["area_sqft"], edges, labels=labels, right=False).value_counts().reindex(labels).fillna(0)
                sd = pd.DataFrame({"size": labels, "n": bb.values.astype(int)})
                sd["t"] = sd["n"].map("{:,}".format)
                fig = go.Figure(go.Bar(x=sd["size"], y=sd["n"], text=sd["t"], textposition="outside",
                                       marker=dict(color="#34a853", line=dict(width=0)), cliponaxis=False,
                                       hovertemplate="%{x} sq ft: %{y:,} listings<extra></extra>"))
                fig.update_yaxes(title="Listings")
                st.plotly_chart(_style(fig, 360, t=30), use_container_width=True)

        a, b = st.columns(2)
        with a:
            _section(f"How {word.lower()} is spread", "Each bar = number of listings at that level; dashed line = median")
            lp = np.log10(pool["price"].clip(lower=1))
            lo_, hi_ = lp.quantile(.005), lp.quantile(.995)
            cnt, edges = np.histogram(lp.clip(lo_, hi_), bins=36, range=(lo_, hi_))
            mid = (edges[:-1] + edges[1:]) / 2
            lows, highs = 10 ** edges[:-1], 10 ** edges[1:]
            hv = [f"{fmt_short(l)} – {fmt_short(h)}<br>{n:,} listings" for l, h, n in zip(lows, highs, cnt)]
            fig = go.Figure(go.Bar(x=mid, y=cnt, marker=dict(color=ACCENT, line=dict(width=0)),
                                   hovertext=hv, hoverinfo="text", width=(edges[1] - edges[0]) * 0.9))
            tv, tt_ = _log_ticks(10 ** lo_, 10 ** hi_)
            fig.update_xaxes(tickvals=np.log10(tv), ticktext=tt_, title=None)
            fig.update_yaxes(title="Listings")
            fig.add_vline(x=np.log10(med), line_dash="dash", line_color=INK,
                          annotation_text=f"Median {fmt_short(med)}", annotation_position="top")
            st.plotly_chart(_style(fig, 360, t=30), use_container_width=True)
        with b:
            if kind == "plots":
                _section("Plot sizes", "How many listings in each plot size")
                m = pool["size_u"] * UNITS[unit] / MARLA_SQFT
                edges = [0, 3, 5, 7, 10, 15, 20, 40, np.inf]
                labels = ["< 3 marla", "3-5", "5-7", "7-10", "10-15", "15-20", "1-2 kanal", "2+ kanal"]
                bb = pd.cut(m, edges, labels=labels, right=False).value_counts().reindex(labels).fillna(0)
                sd = pd.DataFrame({"size": labels, "n": bb.values.astype(int)})
                sd["t"] = sd["n"].map("{:,}".format)
                fig = go.Figure(go.Bar(x=sd["size"], y=sd["n"], text=sd["t"], textposition="outside",
                                       marker=dict(color=ACCENT, line=dict(width=0)), cliponaxis=False,
                                       hovertemplate="%{x}: %{y:,} listings<extra></extra>"))
                fig.update_yaxes(title="Listings")
                st.plotly_chart(_style(fig, 360, t=30), use_container_width=True)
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

    # ======================= COMPARE CITIES =======================
    with tabs[1]:
        if not multi_city:
            st.info("Choose **All Cities** in the filter card to compare cities.")
        else:
            cs = pool.groupby("city", observed=True)["price"].agg(
                n="size", med="median", p25=lambda s: s.quantile(.25), p75=lambda s: s.quantile(.75)).reset_index()
            cs = cs[cs["n"] >= 5].sort_values("med", ascending=False)
            cs["city"] = cs["city"].astype(str)
            _section(f"Typical {word.lower()} by city",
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
            with a:
                _section(f"Median {per} by city", "Fair comparison when plot or unit sizes differ")
                cp = pool.groupby("city", observed=True)["ppu"].agg(["median", "size"]).reset_index()
                cp = cp[cp["size"] >= 5].sort_values("median", ascending=False)
                cp["city"] = cp["city"].astype(str)
                cp["t"] = cp["median"].map(fmt_short)
                cp["h"] = cp["city"] + ": " + cp["median"].map(fmt_price)
                st.plotly_chart(_hbar(cp, "city", "median", "t", hover="h",
                                      colors=[city_color(x) for x in cp["city"]]), use_container_width=True)
            with b:
                if kind == "plots":
                    _section("Price of a typical plot by size", "Median price; blank = fewer than 5 listings")
                    edges = [0, 3, 5, 7, 10, 15, 20, 40, np.inf]
                    labels = ["< 3 marla", "3-5", "5-7", "7-10", "10-15", "15-20", "1-2 kanal", "2+ kanal"]
                    rows_name, rows_lab = "size_bucket", "Plot size"
                    pool["_row"] = pd.cut(pool["area_sqft"] / MARLA_SQFT, edges, labels=labels, right=False)
                    row_order = labels
                elif kind == "residential":
                    _section("Rent by bedrooms and city", "Median monthly rent; blank = fewer than 5 listings")
                    pool["_row"] = pool["bedrooms"].where(pool["bedrooms"].between(1, 6)).map(
                        lambda v: f"{int(v)} bed" if pd.notna(v) else np.nan)
                    row_order = [f"{i} bed" for i in range(1, 7)]
                else:
                    _section("Typical price by property type", "Median; blank = fewer than 5 listings")
                    pool["_row"] = pool["property_type"].astype(str)
                    row_order = list(pool["_row"].value_counts().index)
                hm = pool.dropna(subset=["_row"]).groupby(["_row", "city"], observed=True)["price"].agg(["median", "size"]).reset_index()
                hm = hm[hm["size"] >= 5]
                cities_order = list(cs["city"])
                z = hm.pivot(index="_row", columns="city", values="median")
                z = z.reindex(index=[r_ for r_ in row_order if r_ in z.index],
                              columns=[c_ for c_ in cities_order if c_ in z.columns])
                if z.empty:
                    st.info("Not enough listings for this view.")
                else:
                    zl = np.log10(z)
                    fig = go.Figure(go.Heatmap(
                        z=zl.values, x=list(z.columns), y=list(z.index), showscale=False, xgap=2, ygap=2,
                        colorscale=GREENS, text=[[fmt_short(v) if pd.notna(v) else "" for v in row] for row in z.values],
                        texttemplate="%{text}", textfont=dict(size=12),
                        hovertemplate="%{y} in %{x}<br>Median %{text}<extra></extra>"))
                    fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK))
                    fig.update_xaxes(side="top", tickfont=dict(color=INK))
                    st.plotly_chart(_style(fig, max(300, 42 * len(z) + 90)), use_container_width=True)

            _section(f"Spread of {per} within each city",
                     "Box = middle 50%, line = median. A tall box means prices vary a lot inside that city")
            bx = pool[pool["city"].isin(cs["city"])].dropna(subset=["ppu"])
            fig = go.Figure()
            for cname in cs["city"]:
                v = bx.loc[bx["city"].astype(str) == cname, "ppu"]
                fig.add_trace(go.Box(y=v, name=cname, marker_color=city_color(cname), boxpoints=False,
                                     line=dict(width=1.6), fillcolor="rgba(0,0,0,0)"))
            tv, tl = _log_ticks(bx["ppu"].quantile(.01), bx["ppu"].quantile(.99))
            fig.update_yaxes(type="log", tickvals=tv, ticktext=tl, range=[
                np.log10(bx["ppu"].quantile(.01)), np.log10(bx["ppu"].quantile(.99))])
            fig.update_xaxes(tickfont=dict(color=INK))
            st.plotly_chart(_style(fig, 400), use_container_width=True)

    # ======================= AREAS =======================
    with tabs[2]:
        g = pool.groupby(["city", "area"], observed=True).agg(
            n=("price", "size"), med=("price", "median"), ppu=("ppu", "median"),
            size=("size_u", "median")).reset_index()
        g["area"] = g["area"].astype(str)
        g["city"] = g["city"].astype(str)
        g["name"] = g["area"] + (" (" + g["city"] + ")" if multi_city else "")
        c1, c2 = st.columns([1, 2])
        min_n = c1.slider("Minimum listings per area", 3, 100, 15, key=k("minn"))
        c2.caption("Areas with only a few listings are hidden because their median is not reliable.")
        gg = g[g["n"] >= min_n]
        if len(gg) < 2:
            st.info("Very few areas have that many listings under the current filters. Lower the minimum above.")
        else:
            _section("Market map", f"Box size = number of listings. Colour = median {per} (darker = more expensive)")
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

            a, b = st.columns(2)
            top = gg.sort_values("ppu", ascending=False).head(10).copy()
            low = gg.sort_values("ppu").head(10).copy()
            for d in (top, low):
                d["t"] = d["ppu"].map(fmt_short)
                d["h"] = d["name"] + ": " + d["ppu"].map(fmt_price) + " " + per + " (" + d["n"].astype(str) + " listings)"
            with a:
                _section(f"Most expensive areas ({per})")
                st.plotly_chart(_hbar(top, "name", "ppu", "t", hover="h", color=ACCENT), use_container_width=True)
            with b:
                _section(f"Most affordable areas ({per})")
                st.plotly_chart(_hbar(low, "name", "ppu", "t", hover="h", color=ACCENT3), use_container_width=True)


    # ======================= DEALS =======================
    with tabs[3]:
        what = "rents" if rent else "prices"
        _section(f"Listings priced well below their area",
                 f"Compared with other {'rentals' if rent else 'listings'} of the same type in the same area, by {per}")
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
        thr = st.slider("At least this much cheaper than the area median (%)", 20, 80, 40, 5, key=k("thr"))
        hit = d[d["below"] >= thr].sort_values("below", ascending=False)
        if hit.empty:
            st.info("No listings are that far below their area. Lower the percentage above.")
        else:
            c = st.columns(3)
            c[0].metric("Listings found", f"{len(hit):,}")
            c[1].metric("Typical discount", f"{hit['below'].median():.0f}% below area")
            c[2].metric("Areas involved", f"{hit[['_c', '_a']].drop_duplicates().shape[0]:,}")
            by_area = hit.groupby(["_c", "_a"]).size().sort_values(ascending=False).head(10).reset_index(name="n")
            by_area["name"] = by_area["_a"] + (" (" + by_area["_c"] + ")" if multi_city else "")
            by_area["t"] = by_area["n"].map("{:,}".format)
            _section("Areas with the most cheap listings")
            st.plotly_chart(_hbar(by_area, "name", "n", "t", color=ACCENT3), use_container_width=True)
            out = hit.head(300)
            tbl = pd.DataFrame({
                "City": out["_c"], "Area": out["_a"], "Type": out["_t"], word: out["price"].map(fmt_price),
                "Size": out["area_raw"], f"Area median {per}": out["a_med"].map(fmt_price),
                f"This listing {per}": out["ppu"].map(fmt_price), "Cheaper by": out["below"].map(lambda v: f"{v:.0f}%"),
                "Title": out["title"], "Link": out["url"]})
            st.dataframe(tbl, use_container_width=True, hide_index=True, height=480,
                         column_config={"Link": st.column_config.LinkColumn("Link", display_text="Open")})
            st.caption("A very low price can also mean a wrong size or price typed by the advertiser, "
                       "or a different kind of property. Only listings of a similar size to the rest of their area are compared. "
                       "Open the listing to check before relying on it.")

        fs = pd.to_datetime(pool["first_seen"], errors="coerce").dt.date.value_counts().sort_index().reset_index()
        fs.columns = ["day", "n"]
        if len(fs) >= 2:
            _section("New listings per week", "How many listings we saw for the first time on each update")
            fig = go.Figure(go.Bar(x=fs["day"], y=fs["n"], marker=dict(color=ACCENT, line=dict(width=0)),
                                   hovertemplate="%{x}: %{y:,} new listings<extra></extra>"))
            st.plotly_chart(_style(fig, 260, t=10), use_container_width=True)

    # ======================= BROWSE =======================
    with tabs[4]:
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

    last = pd.to_datetime(df["last_seen"], errors="coerce").max()
    if pd.notna(last):
        st.caption(f"Data last refreshed: {last:%d %b %Y}")
