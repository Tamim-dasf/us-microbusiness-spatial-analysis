
"""
US Microbusiness Dashboard (2019-2022)
Run from the project folder:  streamlit run app.py
Needs: streamlit, pandas, numpy, plotly, geopandas, pyarrow
Reads the files created by the notebook in ./processed_data
"""
import inspect
import json
from pathlib import Path
 
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pyarrow.parquet as pq
import statsmodels.formula.api as smf
import streamlit as st

# ------------------------------------------------------------------
# Config and palette
# ------------------------------------------------------------------
st.set_page_config(
    page_title="US Microbusiness Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
 
DATA_DIR = Path(__file__).parent / "processed_data"
 
NAVY, TEAL, AMBER = "#3B1F14", "#C2410C", "#E9A23B"  # espresso, burnt orange, gold
RED, BLUE, GREY, INK, MUTED = "#9B1C31", "#2E5A88", "#B8A58D", "#24140C", "#6B5546"
GRID, AXIS = "#E2D3BF", "#8C7663"  # chart gridlines and axis lines
SCALE = ["#FCE3B0", "#F7B45C", "#E9762B", "#C2410C", "#8E1B1B", "#4A0D16"]
 
CLUSTER_ORDER = ["High-High", "Low-Low", "High-Low", "Low-High", "Not significant"]
CLUSTER_COLORS = {
    "High-High": RED,
    "Low-Low": BLUE,
    "High-Low": "#EE8A3C",
    "Low-High": "#7FA3CC",
    "Not significant": "#D6C8B5",
}
 
DENS, ACT = "annual_microbusiness_density", "annual_active"
 
REGIONS = {
    "Northeast": ["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"],
    "Midwest": ["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"],
    "South": ["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV", "AL", "KY", "MS", "TN", "AR", "LA", "OK", "TX"],
    "West": ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "CA", "OR", "WA"],
}
DIVERGING = ["#1F4673", "#86A9CF", "#F5EEE4", "#F08A4B", "#A8320A"]
 
INDICATORS = {
    "pct_bb": "Broadband access (%)",
    "pct_college": "College educated (%)",
    "pct_foreign_born": "Foreign-born residents (%)",
    "pct_it_workers": "IT workers (%)",
    "median_hh_inc": "Median household income ($)",
}
 
STATES = {
    "01": "AL", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT",
    "10": "DE", "11": "DC", "12": "FL", "13": "GA", "16": "ID", "17": "IL",
    "18": "IN", "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME",
    "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO",
    "30": "MT", "31": "NE", "32": "NV", "33": "NH", "34": "NJ", "35": "NM",
    "36": "NY", "37": "NC", "38": "ND", "39": "OH", "40": "OK", "41": "OR",
    "42": "PA", "44": "RI", "45": "SC", "46": "SD", "47": "TN", "48": "TX",
    "49": "UT", "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI",
    "56": "WY",
}
 
# ------------------------------------------------------------------
# Styling
# ------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
html, body, .stApp, [class*="st-"] { font-family: 'IBM Plex Sans', sans-serif; }
.stApp { background: #F6EEE3; color: #2A1A12; }
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stAlert"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp label,
.stApp label p { color: #2A1A12; }
[data-baseweb="select"] [role="combobox"],
[data-baseweb="select"] input { color: #2A1A12; }
.stApp [data-testid="stButton"] button,
.stApp [data-testid="stDownloadButton"] button {
  background: #FFFFFF; border-color: #B8A48F; color: #3B1F14;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1rem; max-width: 1500px; }
 
section[data-testid="stSidebar"] { background: #FFFBF5; border-right: 1px solid #E6D6C2; }
 
.banner { background: linear-gradient(100deg, #3B1F14 0%, #8A2E0E 100%);
  border-radius: 14px; padding: 22px 28px; margin-bottom: 14px; color: #fff;
  display: flex; align-items: center; gap: 22px; }
.flag { width: 96px; height: 50px; flex: none; border-radius: 4px; position: relative;
  box-shadow: 0 2px 8px rgba(0,0,0,.35);
  background: repeating-linear-gradient(180deg, #B22234 0, #B22234 3.85px, #fff 3.85px, #fff 7.7px); }
.flag::before { content: ''; position: absolute; left: 0; top: 0; width: 40%; height: 53.8%;
  background: radial-gradient(circle, #fff 1.1px, transparent 1.4px) 0 0 / 7px 6px, #3C3B6E; }
.banner h1 { font-size: 1.7rem; font-weight: 700; margin: 0; color: #fff; padding: 0; }
.banner p { margin: 6px 0 0 0; color: #F5D9C3; font-size: 0.95rem; }
.banner .pill { display: inline-block; background: #E9A23B; color: #3B1F14; font-weight: 600;
  border-radius: 999px; padding: 2px 12px; font-size: 0.8rem; margin-top: 10px; margin-right: 6px; }
 
.kpi { background: #fff; border: 1px solid #E6D6C2; border-left: 5px solid #C2410C;
  border-radius: 10px; padding: 12px 14px; height: 100%; min-height: 112px; overflow: hidden; }
.kpi .label { color: #7A6558; font-size: 0.82rem; font-weight: 500; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.kpi .value { color: #3B1F14; font-size: clamp(1.3rem, 1.5vw, 1.75rem); font-weight: 700; line-height: 1.3;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi .foot { font-size: 0.8rem; color: #7A6558; min-height: 1.2rem; }
.kpi .up { color: #2F7D32; font-weight: 600; }
.kpi .down { color: #B3261E; font-weight: 600; }
 
div[data-testid="stPlotlyChart"] { background: #fff; border: 1px solid #E6D6C2;
  border-radius: 12px; padding: 6px; }
 
.stTabs [data-baseweb="tab-list"] { gap: 4px; background: #fff; padding: 6px;
  border-radius: 12px; border: 1px solid #E6D6C2; }
.stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 8px 18px; height: auto; }
.stTabs [aria-selected="true"] { background: #3B1F14; }
.stTabs [aria-selected="true"] p { color: #fff; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.note { color: #7A6558; font-size: 0.85rem; margin: 6px 0 2px 2px; }
section[data-testid="stSidebar"] h5 { color: #3B1F14; font-size: 0.95rem; font-weight: 700;
  margin: 18px 0 6px 0; padding-bottom: 4px; border-bottom: 2px solid #C2410C; }
.side-head { display: flex; align-items: center; gap: 10px; background: linear-gradient(100deg, #3B1F14, #8A2E0E);
  color: #fff; border-radius: 12px; padding: 12px 14px; margin-bottom: 8px; line-height: 1.25; }
.side-head span { color: #F5D9C3; font-size: 0.78rem; }
.flag.mini { zoom: 0.5; box-shadow: none; }
.chip { background: #FDEBD3; border: 1px solid #F4C38A; color: #3B1F14; border-radius: 10px;
  padding: 10px 12px; margin-top: 10px; font-size: 0.9rem; }
span[data-baseweb="tag"] { background: #3B1F14 !important; }
span[data-baseweb="tag"] span { color: #fff !important; }
[data-testid="stSlider"] [role="slider"] { background-color: #C2410C !important; box-shadow: none !important; }
</style>
""",
    unsafe_allow_html=True,
)
 
# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
_PLOTLY_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters
 
 
def show(fig, key=None):
    kwargs = {"config": {"displayModeBar": False}, "key": key}
    if _PLOTLY_HAS_WIDTH:
        kwargs["width"] = "stretch"
    else:
        kwargs["use_container_width"] = True
    st.plotly_chart(fig, **kwargs)
 
 
def style(fig, height=380, title=None):
    fig.update_layout(
        template="plotly_white",
        height=height,
        title=dict(text=title, x=0.01, font=dict(size=15, color=NAVY)) if title else None,
        font=dict(family="IBM Plex Sans, sans-serif", color=INK),
        margin=dict(l=14, r=14, t=50 if title else 14, b=14),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(orientation="h", y=1.08, x=0, title_text="",
                    font=dict(size=13, color=INK), bgcolor="rgba(255,255,255,0)"),
        hoverlabel=dict(bgcolor=NAVY, bordercolor=NAVY, font=dict(color="white", size=13)),
    )
    axis = dict(tickfont=dict(size=12, color=INK), title_font=dict(size=13, color=NAVY),
                gridcolor=GRID, linecolor=AXIS, showline=True, zerolinecolor=AXIS, tickcolor=AXIS)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fig.update_coloraxes(colorbar=dict(tickfont=dict(size=12, color=INK), title_font=dict(color=NAVY),
                                       outlinecolor=AXIS, outlinewidth=1))
    return fig
 
 
def kpi(label, value, delta=None, foot="", tip=""):
    delta_html = ""
    if delta is not None and not pd.isna(delta):
        cls, arrow = ("up", "▲") if delta >= 0 else ("down", "▼")
        delta_html = f'<span class="{cls}">{arrow} {abs(delta):.1f}%</span> '
    return (
        f'<div class="kpi" title="{tip}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div>'
        f'<div class="foot">{delta_html}{foot}</div></div>'
    )
 
 
def pct_change(new, old):
    if old is None or pd.isna(old) or old == 0:
        return None
    return (new - old) / old * 100
 
 
def compact(n):
    """20830312 -> 20.83M, 5400 -> 5.4K"""
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return f"{n:,.0f}"
 
 
def choropleth(**kwargs):
    """Works on new (choropleth_map) and older (choropleth_mapbox) Plotly."""
    if hasattr(px, "choropleth_map"):
        return px.choropleth_map(map_style="carto-positron", **kwargs)
    return px.choropleth_mapbox(mapbox_style="carto-positron", **kwargs)
 
 
DONUT_COLORS = [NAVY, TEAL, AMBER, RED, BLUE, "#E07A5F", "#8C6A4F", "#6B8F71", GREY]
 
 
def donut(labels, values, colors, title, center=""):
    fig = go.Figure(go.Pie(
        labels=list(labels), values=list(values), hole=0.58, sort=False,
        marker=dict(colors=colors, line=dict(color="white", width=2)),
        textinfo="percent", textfont=dict(size=13),
        outsidetextfont=dict(color=INK), hovertemplate="%{label}: %{value:,.0f} (%{percent})<extra></extra>"))
    fig.add_annotation(text=center, showarrow=False, font=dict(size=22, color=NAVY))
    style(fig, 340, title)
    fig.update_layout(legend=dict(orientation="v", y=0.5, x=1.02))
    return fig
 
 
# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------
REQUIRED = [
    "microbusiness_census.parquet",
    "annual_county_data.parquet",
    "annual_lisa.parquet",
    "annual_moran.csv",
]
missing = [f for f in REQUIRED if not (DATA_DIR / f).exists()]
if missing:
    st.error(
        f"Missing files in `{DATA_DIR}`: {', '.join(missing)}. "
        "Run the notebook to the end (Step 11) and keep the `processed_data` "
        "folder next to app.py."
    )
    st.stop()
 
 
def read_without_geometry(path):
    names = [c for c in pq.ParquetFile(path).schema_arrow.names if c != "geometry"]
    return pd.read_parquet(path, columns=names)
 
 
def pick(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None
 
 
@st.cache_data(show_spinner="Loading data…")
def load_tables():
    micro = pd.read_parquet(DATA_DIR / "microbusiness_census.parquet")
    micro["cfips"] = micro["cfips"].astype(str).str.zfill(5)
    micro["first_day_of_month"] = pd.to_datetime(micro["first_day_of_month"])
    micro["year"] = micro["first_day_of_month"].dt.year
    micro["state"] = micro["cfips"].str[:2].map(STATES)
 
    annual = read_without_geometry(DATA_DIR / "annual_county_data.parquet")
    lisa = read_without_geometry(DATA_DIR / "annual_lisa.parquet")
    for df in (annual, lisa):
        df["cfips"] = df["cfips"].astype(str).str.zfill(5)
        df["year"] = df["year"].astype(int)
        df["state"] = df["cfips"].str[:2].map(STATES)
 
    # County names (the column name depends on the shapefile)
    name_col = pick(annual, ["NAMELSAD", "NAME", "name", "namelsad"])
    base = annual.drop_duplicates("cfips")
    names = base[name_col] if name_col else base["cfips"]
    lookup = pd.DataFrame({"cfips": base["cfips"].values, "county": names.values})
    lookup["state"] = lookup["cfips"].str[:2].map(STATES)
    lookup["label"] = lookup["county"].astype(str) + ", " + lookup["state"].fillna("")
 
    keep = ["cfips", "year", DENS, ACT]
    annual = annual[keep + ["state"]].merge(lookup[["cfips", "label"]], on="cfips", how="left")
    lisa_keep = [c for c in ["cfips", "year", DENS, "local_I", "local_p", "lisa_cluster", "state"] if c in lisa.columns]
    lisa = lisa[lisa_keep].merge(lookup[["cfips", "label"]], on="cfips", how="left")
    lisa["lisa_cluster"] = lisa["lisa_cluster"].fillna("Not significant")
 
    # County-year table for the socioeconomic page
    ind_cols = [c for c in INDICATORS if c in micro.columns]
    socio = micro.groupby(["cfips", "year"], as_index=False).agg(
        density=("microbusiness_density", "mean"),
        **{c: (c, "mean") for c in ind_cols},
    )
    socio = socio.merge(lookup[["cfips", "label", "state"]], on="cfips", how="left")
 
    moran_a = pd.read_csv(DATA_DIR / "annual_moran.csv")
    moran_m = None
    if (DATA_DIR / "monthly_moran.csv").exists():
        moran_m = pd.read_csv(DATA_DIR / "monthly_moran.csv", parse_dates=["date"])
 
    extra = {}
    for name in ["state_moran", "state_moran_summary", "moran_summary"]:
        path = DATA_DIR / f"{name}.csv"
        extra[name] = pd.read_csv(path, dtype={"state_fips": str}) if path.exists() else None
 
    return micro, annual, lisa, socio, ind_cols, moran_a, moran_m, extra
 
 
@st.cache_resource(show_spinner="Preparing county map…")
def load_geometry():
    g = gpd.read_parquet(DATA_DIR / "annual_county_data.parquet", columns=["cfips", "geometry"])
    g["cfips"] = g["cfips"].astype(str).str.zfill(5)
    g = g.drop_duplicates("cfips").set_index("cfips")
    g = g.to_crs(epsg=4326)
    g["geometry"] = g.geometry.simplify(0.02, preserve_topology=True)
    pts = g.geometry.representative_point()
    centers = pd.DataFrame({"lon": pts.x, "lat": pts.y}, index=g.index)
    geojson = json.loads(g[["geometry"]].to_json())  # feature id = cfips
    return geojson, centers
 
 
micro, annual, lisa, socio, ind_cols, moran_a, moran_m, extra = load_tables()
geojson, centers = load_geometry()
years = sorted(annual["year"].unique().tolist())
DMAX = float(np.ceil(annual[DENS].quantile(0.995)))
 
 
def view(cfips):
    """Map center and zoom that fit the selected counties."""
    c = centers.loc[centers.index.intersection(cfips)]
    spread = max(np.ptp(c["lon"]), np.ptp(c["lat"]) * 1.3, 1)
    return {"lat": c["lat"].mean(), "lon": c["lon"].mean()}, float(np.clip(np.log2(360 / spread) - 0.6, 3, 7))
 
# ------------------------------------------------------------------
# Sidebar filters
# ------------------------------------------------------------------
rv = st.session_state.setdefault("rv", 0)  # bumping this resets every widget
 
 
def reset_filters():
    st.session_state["rv"] += 1
 
 
with st.sidebar:
    st.markdown('<div class="side-head"><div class="flag mini"></div><div><b>Control panel</b><br>'
                '<span>Every chart follows these filters</span></div></div>', unsafe_allow_html=True)
 
    st.markdown("##### Time")
    year = st.select_slider("Year", options=years, value=years[-1], key=f"f_year_{rv}")
    base_opts = [y for y in years if y != year]
    base_year = st.selectbox("Compare against", base_opts, index=0, key=f"f_base_{rv}",
                             help="Baseline year for the KPI changes, change map, cluster moves and top movers.")
 
    st.markdown("##### Geography")
    regions = st.multiselect("Quick regions", list(REGIONS), placeholder="Add a whole region", key=f"f_reg_{rv}")
    picked = st.multiselect("States", sorted(set(STATES.values())), placeholder="Add single states", key=f"f_st_{rv}")
 
    st.markdown("##### Counties")
    lo, hi = st.slider("Density range (selected year)", 0.0, DMAX, (0.0, DMAX), step=0.5, key=f"f_rng_{rv}",
                       help="The top of the slider means 'no upper limit'.")
    cl_sel = st.multiselect("LISA cluster type", CLUSTER_ORDER, placeholder="All cluster types", key=f"f_cl_{rv}")
 
    st.button("Reset all filters", on_click=reset_filters, use_container_width=True)
    summary = st.empty()
    st.divider()
    with st.expander("About the data"):
        st.write(
            "Microbusiness density is the number of microbusinesses per 100 adults. "
            "Annual values are the average of the monthly values. "
            "Census indicators are only available up to 2021. "
            "LISA clusters and Moran's I were computed on the whole contiguous US; "
            "filters only change what is displayed. Density and cluster filters use the selected year."
        )
 
states = sorted(set(picked) | {x for r in regions for x in REGIONS[r]})
cur_all = annual[annual["year"] == year]
keep = None
if lo > 0 or hi < DMAX or cl_sel:
    ok = cur_all.loc[cur_all[DENS].between(lo, np.inf if hi >= DMAX else hi), "cfips"]
    if cl_sel:
        in_cl = lisa.loc[(lisa["year"] == year) & lisa["lisa_cluster"].isin(cl_sel), "cfips"]
        ok = ok[ok.isin(in_cl)]
    keep = set(ok)
 
 
def scope(df):
    if states:
        df = df[df["state"].isin(states)]
    if keep is not None:
        df = df[df["cfips"].isin(keep)]
    return df
 
 
ann = scope(annual)
cur = ann[ann["year"] == year]
prev = ann[ann["year"] == base_year]
scope_label = ", ".join(states) if 0 < len(states) <= 6 else (f"{len(states)} states" if states else "Contiguous US")
summary.markdown(f'<div class="chip"><b>{cur["cfips"].nunique():,}</b> of {cur_all["cfips"].nunique():,} '
                 f'counties selected</div>', unsafe_allow_html=True)
 
# ------------------------------------------------------------------
# Banner and KPIs
# ------------------------------------------------------------------
st.markdown(
    f"""
<div class="banner">
  <div class="flag"></div>
  <div>
  <h1>US Microbusiness Dashboard</h1>
  <p>How microbusiness density evolved across US counties, and where high and low clusters emerge.</p>
  <span class="pill">{year}</span><span class="pill">{scope_label}</span></div>
</div>
""",
    unsafe_allow_html=True,
)
 
def corr_by_year(df):
    """Pearson r between density and every Census indicator, for each Census year (follows the filters)."""
    rows = []
    for y in sorted(df["year"].unique()):
        sub = scope(df[df["year"] == y])
        for c in ind_cols:
            v = sub[[c, "density"]].dropna()
            if len(v) >= 3:
                rows.append({"year": y, "indicator": c, "r": v[c].corr(v["density"]), "n": len(v)})
    return pd.DataFrame(rows, columns=["year", "indicator", "r", "n"])
 
 
def granger_panel(df, cause, effect):
    """Panel Granger test: does last year's `cause` help predict this year's `effect`,
    once last year's `effect` and year effects are accounted for?
    effect_t = a + b*effect_(t-1) + g*cause_(t-1) + year FE, SE clustered by county; H0: g = 0."""
    d = df[["cfips", "year", cause, effect]].dropna().sort_values(["cfips", "year"])
    g = d.groupby("cfips")
    d = d.assign(y_lag=g[effect].shift(1), x_lag=g[cause].shift(1), gap=d["year"] - g["year"].shift(1))
    d = d[d["gap"] == 1].dropna(subset=["y_lag", "x_lag"])
    if len(d) < 30 or d["cfips"].nunique() < 10 or d["x_lag"].std() == 0:
        return None
    sd_x = d["x_lag"].std()
    d = d.assign(x_lag=(d["x_lag"] - d["x_lag"].mean()) / sd_x, y=d[effect])
    formula = "y ~ y_lag + x_lag" + (" + C(year)" if d["year"].nunique() > 1 else "")
    try:
        fit = smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["cfips"].astype("category").cat.codes})
    except Exception:
        return None
    lo, hi = fit.conf_int().loc["x_lag"]
    return {"coef": fit.params["x_lag"], "p": fit.pvalues["x_lag"], "lo": lo, "hi": hi, "t": fit.tvalues["x_lag"],
            "n": int(fit.nobs), "counties": d["cfips"].nunique(), "years": f"{int(d['year'].min()) - 1}-{int(d['year'].max())}"}


corr_df = corr_by_year(socio)
 
mean_d = cur[DENS].mean()
avg_mi = moran_a["Moran_I"].mean()
mi = moran_a.loc[moran_a["year"] == year, "Moran_I"]
mi_txt = f"{mi.iloc[0]:.3f}" if len(mi) else "n/a"
base_lbl = f"vs {base_year}"
has_prev = len(prev) > 0
 
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.markdown(kpi("Average density", f"{mean_d:.2f}", pct_change(mean_d, prev[DENS].mean()) if has_prev else None, base_lbl), unsafe_allow_html=True)
k2.markdown(kpi("Median density", f"{cur[DENS].median():.2f}", pct_change(cur[DENS].median(), prev[DENS].median()) if has_prev else None, base_lbl), unsafe_allow_html=True)
k3.markdown(kpi("Active microbusinesses", compact(cur[ACT].sum()), pct_change(cur[ACT].sum(), prev[ACT].sum()) if has_prev else None, base_lbl, tip=f"{cur[ACT].sum():,.0f} active microbusinesses"), unsafe_allow_html=True)
k4.markdown(kpi("Counties", f"{cur['cfips'].nunique():,}"), unsafe_allow_html=True)
k5.markdown(kpi("Average Moran's I", f"{avg_mi:.3f}"), unsafe_allow_html=True)
k6.markdown(kpi(f"Moran's I, {year}", mi_txt), unsafe_allow_html=True)
st.write("")
 
# Second row: Moran's I inside one state
sm, sms = extra["state_moran"], extra["state_moran_summary"]
one = states[0] if len(states) == 1 else None
val_avg = val_yr = "Select a state"
if one and sm is not None and (sm["state"] == one).any():
    s_all = sm[sm["state"] == one]
    s_yr = s_all[s_all["year"] == year]
    val_avg = f"{s_all['Moran_I'].mean():.3f}"
    val_yr = f"{s_yr.iloc[0]['Moran_I']:.3f}" if len(s_yr) else "n/a"
elif one:
    val_avg = val_yr = "n/a"
 
who = one or "a state"
r1, r2 = st.columns(2)
r1.markdown(kpi(f"Moran's I inside {who}, average", val_avg), unsafe_allow_html=True)
r2.markdown(kpi(f"Moran's I inside {who}, {year}", val_yr), unsafe_allow_html=True)
st.write("")
 
# ------------------------------------------------------------------
# Tabs
# ------------------------------------------------------------------
tab_over, tab_trend, tab_spatial, tab_socio, tab_data = st.tabs(
    ["Overview", "Trends", "Spatial clusters", "Socioeconomics", "Data"]
)
 
# ============================ OVERVIEW ============================
with tab_over:
    metric_label = st.radio(
        "Map indicator",
        ["Microbusiness density", "Active microbusinesses"],
        horizontal=True,
    )
    metric = DENS if metric_label.startswith("Microbusiness") else ACT
 
    left, right = st.columns([1.8, 1])
    with left:
        if cur.empty:
            st.info("No counties match the current filters.")
        else:
            cap = cur[metric].quantile(0.95)
            sel_centers = centers.loc[centers.index.intersection(cur["cfips"])]
            lat, lon = sel_centers["lat"].mean(), sel_centers["lon"].mean()
            spread = max(np.ptp(sel_centers["lon"]), np.ptp(sel_centers["lat"]) * 1.3, 1)
            zoom = float(np.clip(np.log2(360 / spread) - 0.6, 3, 7))
            fig = choropleth(
                data_frame=cur,
                geojson=geojson,
                locations="cfips",
                color=metric,
                hover_name="label",
                hover_data={"cfips": False, metric: ":.2f"},
                color_continuous_scale=SCALE,
                range_color=(0, cap),
                center={"lat": lat, "lon": lon},
                zoom=zoom,
                opacity=0.95,
                labels={DENS: "Density", ACT: "Active"},
            )
            fig.update_traces(marker_line_width=0.2, marker_line_color="white")
            style(fig, 560, f"{metric_label} by county, {year}")
            fig.update_layout(margin=dict(l=0, r=0, t=50, b=0), coloraxis_colorbar=dict(title="", thickness=12, len=0.7))
            show(fig, "map_overview")
            st.markdown('<div class="note">The color scale stops at the 95th percentile so a few extreme counties do not wash out the map.</div>', unsafe_allow_html=True)
    with right:
        top = cur.nlargest(10, metric).sort_values(metric)
        fig = go.Figure(go.Bar(x=top[metric], y=top["label"], orientation="h", marker_color=TEAL,
                               hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
        style(fig, 560, f"Top 10 counties, {year}")
        fig.update_xaxes(showgrid=True, gridcolor=GRID)
        show(fig, "top10")
 
    hi = cur[DENS].quantile(0.99) if len(cur) else 1
    fig = px.histogram(cur[cur[DENS] <= hi], x=DENS, nbins=40, color_discrete_sequence=[TEAL])
    fig.add_vline(x=cur[DENS].median(), line_dash="dash", line_color=NAVY, annotation_text="median")
    fig.update_layout(xaxis_title="Microbusiness density", yaxis_title="Counties", bargap=0.05)
    show(style(fig, 340, f"How density is distributed, {year}"), "hist")
 
    d1, d2 = st.columns(2)
    tier_names = ["Low", "Lower-middle", "Upper-middle", "High"]
    with d1:
        q = annual.loc[annual["year"] == year, DENS].quantile([0.25, 0.5, 0.75]).tolist()
        tiers = (pd.cut(cur[DENS], [-np.inf] + q + [np.inf], labels=tier_names)
                 .value_counts().reindex(tier_names).fillna(0))
        show(donut(tiers.index, tiers.values, ["#F7B45C", "#E9762B", "#A3231F", "#4A0D16"],
                   f"Counties by national density quartile, {year}", f"{int(tiers.sum()):,}"), "donut_tiers")
    with d2:
        g = cur.groupby("state")[ACT].sum().sort_values(ascending=False)
        pie = pd.concat([g.head(8), pd.Series({"Other": g.iloc[8:].sum()})]) if len(g) > 8 else g
        show(donut(pie.index, pie.values, DONUT_COLORS, f"Share of active microbusinesses, {year}",
                   f"{pie.sum():,.0f}"), "donut_active")
 
# ============================= TRENDS =============================
with tab_trend:
    m = scope(micro)
 
    t1, t2 = st.columns(2)
    with t1:
        heat = m.assign(month=m["first_day_of_month"].dt.month).pivot_table(
            index="year", columns="month", values="microbusiness_density", aggfunc="mean")
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        fig = go.Figure(go.Heatmap(
            z=heat.values, x=[month_names[i - 1] for i in heat.columns], y=heat.index.astype(str),
            colorscale=SCALE, colorbar=dict(thickness=10),
            hovertemplate="%{y} %{x}: %{z:.2f}<extra></extra>"))
        show(style(fig, 360, "Average density by month and year"), "heat")
    with t2:
        st_rank = (cur.groupby("state")[DENS].mean().nlargest(15).sort_values().reset_index())
        fig = go.Figure(go.Bar(x=st_rank[DENS], y=st_rank["state"], orientation="h", marker_color=NAVY,
                               hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
        show(style(fig, 360, f"States with the highest average density, {year}"), "state_rank")
 
    t3, t4 = st.columns(2)
    with t3:
        tm = cur.groupby("state").agg(active=(ACT, "sum"), density=(DENS, "mean")).reset_index()
        fig = px.treemap(tm, path=["state"], values="active", color="density", color_continuous_scale=SCALE)
        fig.update_layout(coloraxis_colorbar=dict(title="Density", thickness=10))
        show(style(fig, 380, f"Active microbusinesses by state, colored by density, {year}"), "treemap")
    with t4:
        fig = px.box(ann, x="year", y=DENS, color_discrete_sequence=[TEAL])
        fig.update_yaxes(range=[0, ann[DENS].quantile(0.99)])
        fig.update_layout(xaxis_title="", yaxis_title="Density")
        show(style(fig, 380, "How density is spread across counties, by year"), "box")
 
    # --- change since the baseline year ---
    base_d = scope(annual[annual["year"] == base_year]).set_index("cfips")[DENS].rename("base")
    chg = cur.set_index("cfips")[[DENS, "label", "state"]].join(base_d, how="inner")
    chg["delta"] = chg[DENS] - chg["base"]
    if len(chg):
        b1, b2 = st.columns([1.6, 1])
        with b1:
            cap = max(chg["delta"].abs().quantile(0.95), 0.01)
            ctr, zm = view(chg.index)
            fig = choropleth(data_frame=chg.reset_index(), geojson=geojson, locations="cfips", color="delta",
                             hover_name="label", hover_data={"cfips": False, "delta": ":+.2f", "base": ":.2f", DENS: ":.2f"},
                             color_continuous_scale=DIVERGING, range_color=(-cap, cap), center=ctr, zoom=zm, opacity=0.95,
                             labels={"delta": "Change", "base": str(base_year), DENS: str(year)})
            fig.update_traces(marker_line_width=0.2, marker_line_color="white")
            style(fig, 480, f"Change in density, {base_year} to {year}")
            fig.update_layout(margin=dict(l=0, r=0, t=50, b=0), coloraxis_colorbar=dict(title="", thickness=12, len=0.7))
            show(fig, "map_change")
        with b2:
            mv = chg.groupby("state")["delta"].mean().sort_values()
            mv = mv if len(mv) <= 16 else pd.concat([mv.head(8), mv.tail(8)])
            fig = go.Figure(go.Bar(x=mv.values, y=mv.index, orientation="h",
                                   marker_color=[TEAL if v >= 0 else BLUE for v in mv.values],
                                   hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
            show(style(fig, 480, f"Biggest state movers, {base_year} to {year}"), "movers")
 
    b3, b4 = st.columns(2)
    with b3:
        yoy = ann.groupby("year")[DENS].mean().pct_change().mul(100).dropna().reset_index(name="pct")
        if len(yoy):
            fig = px.bar(yoy, x="year", y="pct", text_auto=".1f", color_discrete_sequence=[AMBER])
            fig.update_xaxes(dtick=1)
            fig.update_layout(xaxis_title="", yaxis_title="% change in average density")
            show(style(fig, 360, "Year-over-year growth"), "yoy")
    with b4:
        top_states = cur.groupby("state")[ACT].sum().nlargest(6).index
        ms = (m[m["state"].isin(top_states)].groupby(["first_day_of_month", "state"])["microbusiness_density"]
              .mean().reset_index())
        fig = px.line(ms, x="first_day_of_month", y="microbusiness_density", color="state",
                      color_discrete_sequence=DONUT_COLORS)
        fig.update_layout(xaxis_title="", yaxis_title="Average density")
        show(style(fig, 360, "Monthly density in the six largest states"), "state_lines")
 
 
# ======================== SPATIAL CLUSTERS ========================
with tab_spatial:
    s1, s2 = st.columns([1, 1.6])
    with s1:
        fig = go.Figure()
        if moran_m is not None:
            fig.add_scatter(x=moran_m["date"], y=moran_m["Moran_I"], mode="lines", name="Monthly",
                            line=dict(color=TEAL, width=2.5))
        fig.add_scatter(x=pd.to_datetime(moran_a["year"].astype(str) + "-07-01"), y=moran_a["Moran_I"],
                        mode="markers", name="Annual", marker=dict(color=AMBER, size=12, line=dict(color=NAVY, width=1.5)))
        fig.add_hline(y=0, line_dash="dash", line_color=MUTED)
        fig.update_layout(yaxis_title="Moran's I")
        show(style(fig, 330, "Global Moran's I over time"), "moran")
        st.markdown('<div class="note">Values above 0 mean counties with similar density sit close together.</div>', unsafe_allow_html=True)
 
        ly = scope(lisa)
        stack = ly.groupby(["year", "lisa_cluster"]).size().reset_index(name="counties")
        fig = px.bar(stack, x="year", y="counties", color="lisa_cluster", color_discrete_map=CLUSTER_COLORS,
                     category_orders={"lisa_cluster": CLUSTER_ORDER})
        fig.update_xaxes(dtick=1)
        fig.update_layout(xaxis_title="", yaxis_title="Counties")
        show(style(fig, 330, "Cluster types by year"), "stack")
 
    with s2:
        ld = scope(lisa[lisa["year"] == year])
        if ld.empty:
            st.info("No counties match the current filters.")
        else:
            sel_centers = centers.loc[centers.index.intersection(ld["cfips"])]
            spread = max(np.ptp(sel_centers["lon"]), np.ptp(sel_centers["lat"]) * 1.3, 1)
            hover = {"cfips": False, "lisa_cluster": True}
            if "local_I" in ld.columns:
                hover.update({"local_I": ":.2f", "local_p": ":.3f"})
            fig = choropleth(
                data_frame=ld,
                geojson=geojson,
                locations="cfips",
                color="lisa_cluster",
                color_discrete_map=CLUSTER_COLORS,
                category_orders={"lisa_cluster": CLUSTER_ORDER},
                hover_name="label",
                hover_data=hover,
                center={"lat": sel_centers["lat"].mean(), "lon": sel_centers["lon"].mean()},
                zoom=float(np.clip(np.log2(360 / spread) - 0.6, 3, 7)),
                opacity=0.95,
            )
            fig.update_traces(marker_line_width=0.2, marker_line_color="white")
            style(fig, 700, f"LISA clusters, {year}")
            fig.update_layout(margin=dict(l=0, r=0, t=50, b=0))
            show(fig, "map_lisa")
 
    counts = scope(lisa[lisa["year"] == year])["lisa_cluster"].value_counts()
    cols = st.columns(len(CLUSTER_ORDER))
    for col, name in zip(cols, CLUSTER_ORDER):
        col.markdown(kpi(name, f"{int(counts.get(name, 0)):,}"), unsafe_allow_html=True)
    st.markdown('<div class="note">High-High: dense counties next to dense counties. Low-Low: sparse next to sparse. High-Low and Low-High are spatial outliers.</div>', unsafe_allow_html=True)
 
    p1, p2 = st.columns([1, 1.6])
    with p1:
        cc = counts.reindex(CLUSTER_ORDER).fillna(0)
        show(donut(cc.index, cc.values, [CLUSTER_COLORS[c] for c in CLUSTER_ORDER],
                   f"Share of counties by cluster, {year}", f"{int(cc.sum()):,}"), "donut_lisa")
    with p2:
        ls = scope(lisa[lisa["year"] == year])
        if "local_I" in ls.columns and DENS in ls.columns and len(ls):
            fig = px.scatter(ls, x=DENS, y="local_I", color="lisa_cluster", color_discrete_map=CLUSTER_COLORS,
                             category_orders={"lisa_cluster": CLUSTER_ORDER}, hover_name="label", opacity=0.85)
            fig.add_hline(y=0, line_dash="dash", line_color=MUTED)
            fig.update_xaxes(range=[0, ls[DENS].quantile(0.995) * 1.05])
            fig.update_layout(xaxis_title="Microbusiness density", yaxis_title="Local Moran's I")
            show(style(fig, 340, "Density vs local Moran's I, by cluster"), "lisa_scatter")
 
    n1, n2 = st.columns([1, 1.6])
    with n1:
        then = lisa.loc[lisa["year"] == base_year, ["cfips", "lisa_cluster"]].rename(columns={"lisa_cluster": "then"})
        now = scope(lisa[lisa["year"] == year])[["cfips", "lisa_cluster"]].rename(columns={"lisa_cluster": "now"})
        mm = then.merge(now, on="cfips")
        ct = pd.crosstab(mm["then"], mm["now"]).reindex(index=CLUSTER_ORDER, columns=CLUSTER_ORDER, fill_value=0)
        fig = go.Figure(go.Heatmap(z=ct.values, x=CLUSTER_ORDER, y=CLUSTER_ORDER, text=ct.values,
                                   texttemplate="%{text}", colorscale=SCALE, showscale=False,
                                   hovertemplate=f"{base_year}: %{{y}}<br>{year}: %{{x}}<br>%{{z}} counties<extra></extra>"))
        fig.update_yaxes(autorange="reversed", title=f"Cluster in {base_year}")
        fig.update_xaxes(title=f"Cluster in {year}")
        show(style(fig, 440, f"How counties moved between clusters"), "transition")
    with n2:
        pl = scope(lisa)
        ny = max(pl["year"].nunique(), 1)
        cnt = pl.pivot_table(index="cfips", columns="lisa_cluster", values="year", aggfunc="count",
                             fill_value=0).reindex(columns=CLUSTER_ORDER, fill_value=0)
        kind = np.select([cnt["High-High"] == ny, cnt["Low-Low"] == ny, (cnt["High-High"] + cnt["Low-Low"]) > 0],
                         ["Persistent hotspot", "Persistent coldspot", "Intermittent hot or cold spot"],
                         default="Not a cluster")
        pdf = pd.DataFrame({"cfips": cnt.index, "type": kind}).merge(
            pl.drop_duplicates("cfips")[["cfips", "label"]], on="cfips", how="left")
        if len(pdf):
            ctr, zm = view(pdf["cfips"])
            pcolors = {"Persistent hotspot": RED, "Persistent coldspot": BLUE,
                       "Intermittent hot or cold spot": AMBER, "Not a cluster": "#D6C8B5"}
            fig = choropleth(data_frame=pdf, geojson=geojson, locations="cfips", color="type", hover_name="label",
                             hover_data={"cfips": False}, color_discrete_map=pcolors,
                             category_orders={"type": list(pcolors)}, center=ctr, zoom=zm, opacity=0.95)
            fig.update_traces(marker_line_width=0.2, marker_line_color="white")
            style(fig, 440, f"Persistent hot and cold spots, {years[0]} to {years[-1]}")
            fig.update_layout(margin=dict(l=0, r=0, t=50, b=0))
            show(fig, "map_persist")
 
    if sms is not None:
        smp = sms.sort_values("avg_moran_I")
        colors = [AMBER if st_ in states else (TEAL if rel else GREY) for st_, rel in zip(smp["state"], smp["reliable"])]
        fig = go.Figure(go.Bar(
            x=smp["state"], y=smp["avg_moran_I"], marker_color=colors,
            customdata=np.c_[smp["n_counties"], smp["significant_years"]],
            hovertemplate="%{x}: I = %{y:.3f}<br>%{customdata[0]} counties, significant in %{customdata[1]} of 4 years<extra></extra>"))
        fig.add_hline(y=0, line_dash="dash", line_color=MUTED)
        fig.update_layout(xaxis_title="", yaxis_title="Average Moran's I inside the state")
        show(style(fig, 380, "How strongly counties cluster inside each state (average of the four years)"), "state_moran")
        st.markdown('<div class="note">Teal: reliable. Grey: fewer than 10 counties, interpret with care. Amber: your selected states.</div>', unsafe_allow_html=True)
 
# ========================= SOCIOECONOMICS =========================
with tab_socio:
    if not ind_cols:
        st.warning("No Census indicators found in the dataset.")
    else:
        valid_years = sorted(socio.loc[socio[ind_cols].notna().any(axis=1), "year"].unique().tolist())
        f1, f2 = st.columns(2)
        indicator = f1.selectbox("Indicator", ind_cols, format_func=lambda c: INDICATORS[c])
        s_year = f2.selectbox("Year (Census data ends in 2021)", valid_years, index=len(valid_years) - 1)
 
        sd = scope(socio[socio["year"] == s_year]).dropna(subset=[indicator, "density"])
        if len(sd) < 3:
            st.info("Not enough counties with data for this selection.")
        else:
            r = sd[indicator].corr(sd["density"])
            slope, intercept = np.polyfit(sd[indicator], sd["density"], 1)
 
            g1, g2 = st.columns([1.7, 1])
            with g1:
                fig = px.scatter(sd, x=indicator, y="density", hover_name="label", opacity=0.75,
                                 color_discrete_sequence=[TEAL])
                xs = np.array([sd[indicator].min(), sd[indicator].max()])
                fig.add_scatter(x=xs, y=slope * xs + intercept, mode="lines", name="Trend",
                                line=dict(color=AMBER, width=3))
                fig.update_yaxes(range=[0, sd["density"].quantile(0.995) * 1.05])
                fig.update_layout(xaxis_title=INDICATORS[indicator], yaxis_title="Average density", showlegend=False)
                show(style(fig, 460, f"Density vs {INDICATORS[indicator].lower()}, {s_year}"), "scatter")
            with g2:
                ind_hist = corr_df[corr_df["indicator"] == indicator]
                st.markdown(kpi(f"Pearson correlation, {s_year}", f"{r:.2f}"), unsafe_allow_html=True)
                st.write("")
                avg_ind = ind_hist["r"].mean() if len(ind_hist) else float("nan")
                st.markdown(kpi("Average correlation, all Census years", f"{avg_ind:.2f}"), unsafe_allow_html=True)
                st.write("")
                corrs = pd.Series({c: sd[c].corr(sd["density"]) for c in ind_cols}).sort_values()
                fig = go.Figure(go.Bar(x=corrs.values, y=[INDICATORS[c] for c in corrs.index], orientation="h",
                                       marker_color=[TEAL if v >= 0 else RED for v in corrs.values],
                                       hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
                fig.update_xaxes(range=[-1, 1])
                show(style(fig, 250, "Correlation with density"), "corrs")
            st.markdown('<div class="note">Correlation shows association, not causation.</div>', unsafe_allow_html=True)

            # --- Granger causality test (recomputed for the chosen indicator and the sidebar filters) ---
            st.markdown(f"##### Causality test: {INDICATORS[indicator].lower()} vs density")
            panel = scope(socio)
            fwd = granger_panel(panel, indicator, "density")
            rev = granger_panel(panel, "density", indicator)

            def verdict(res):
                if res is None:
                    return "n/a", "Not enough counties with two consecutive years of data"
                if res["p"] < 0.01:
                    word = "Strong evidence"
                elif res["p"] < 0.05:
                    word = "Evidence"
                elif res["p"] < 0.10:
                    word = "Weak evidence"
                else:
                    word = "No evidence"
                return f"p = {res['p']:.3f}", f"{word} · {res['counties']:,} counties, {res['years']}"

            ind_name = INDICATORS[indicator].split(" (")[0]
            c1, c2, c3 = st.columns(3)
            v, foot = verdict(fwd)
            c1.markdown(kpi(f"{ind_name} → density", v, foot=foot),
                        unsafe_allow_html=True)
            v, foot = verdict(rev)
            c2.markdown(kpi(f"Density → {ind_name.lower()}", v, foot=foot),
                        unsafe_allow_html=True)
            if fwd is not None:
                c3.markdown(kpi("Effect of +1 SD of the indicator", f"{fwd['coef']:+.3f}",
                                foot=f"density points next year · 95% CI [{fwd['lo']:+.3f}, {fwd['hi']:+.3f}]"),
                            unsafe_allow_html=True)
            else:
                c3.markdown(kpi("Effect of +1 SD of the indicator", "n/a"), unsafe_allow_html=True)


            qlabels = ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]
            sd = sd.assign(group=pd.qcut(sd[indicator].rank(method="first"), 4, labels=qlabels))
            qd = sd.groupby("group", observed=True)["density"].mean().reset_index()
            fig = px.bar(qd, x="group", y="density", color="group", text_auto=".2f",
                         color_discrete_sequence=["#F7B45C", "#E9762B", "#A3231F", "#4A0D16"])
            fig.update_layout(xaxis_title=f"{INDICATORS[indicator]}, counties split into four equal groups",
                              yaxis_title="Average density", showlegend=False)
            show(style(fig, 340, "Average density by group"), "quartiles")
 
 
# ============================== DATA ==============================
with tab_data:
    table = cur[["label", "state", DENS, ACT]].rename(columns={
        "label": "County", "state": "State", DENS: "Density", ACT: "Active businesses"})
    table = table.sort_values("Density", ascending=False)
    st.dataframe(
        table,
        hide_index=True,
        height=520,
        column_config={
            "Density": st.column_config.ProgressColumn(
                "Density", format="%.2f", min_value=0, max_value=float(max(table["Density"].max(), 1))),
            "Active businesses": st.column_config.NumberColumn(format="%d"),
        },
        use_container_width=True,
    )
    st.download_button("Download this table (CSV)", table.to_csv(index=False).encode("utf-8"),
                       file_name=f"microbusiness_{year}.csv", mime="text/csv")