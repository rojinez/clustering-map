# streamlit-app/app.py
import os
import requests
import pandas as pd
import numpy as np
import streamlit as st
import pydeck as pdk

# ---------------------------
# Page
# ---------------------------
st.set_page_config(page_title="Direct Air capture deployment-Canada", layout="wide")
st.title("Direct Air capture deployment-Canada")

DEFAULT_API = os.environ.get("API_URL", "http://127.0.0.1:8000")
api_base = st.sidebar.text_input("FastAPI base URL", value=DEFAULT_API)

# ---------------------------
# Helpers
# ---------------------------
@st.cache_data(ttl=300, show_spinner=False)
def load_schema(api):
    r = requests.get(f"{api.rstrip('/')}/schema", timeout=30)
    r.raise_for_status()
    return r.json()

def coerce_coords(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty: 
        return df
    for c in ("latitude", "longitude"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if {"latitude","longitude"}.issubset(df.columns):
        df = df[df["latitude"].between(-90,90) & df["longitude"].between(-180,180)]
    return df

def post_filter(api, payload):
    r = requests.post(f"{api.rstrip('/')}/filter_points", json=payload, timeout=180)
    r.raise_for_status()
    return pd.DataFrame(r.json())

def default_dir(name: str) -> str:
    if not name: 
        return "Higher is better"
    s = name.lower().replace("_","").replace("-","")
    return "Lower is better" if ("lcor" in s or "cost" in s or "price" in s) else "Higher is better"

def hex_to_rgb(h: str):
    h = h.strip()
    if h.startswith("#") and len(h) == 7:
        return tuple(int(h[i:i+2], 16) for i in (1, 3, 5))
    # fallback: white
    return (255, 255, 255)

def lerp(a: int, b: int, t: float) -> int:
    return int(a + (b - a) * float(t))

# ---------------------------
# Pretty labels (UI only)
# ---------------------------
FIXED_LABELS = {
    "LCOR-B": "levelized cost of removal ($/tonne)",
    "technical_average": "Technical score",
    "environmental_average": "Environmental score",
}
def build_label_maps(columns):
    col_to_label = {c: FIXED_LABELS.get(c, c) for c in columns}
    label_to_col = {v: k for k, v in col_to_label.items()}
    return col_to_label, label_to_col

# ---------------------------
# Sidebar controls
# ---------------------------
schema = {}
try:
    schema = load_schema(api_base)
    st.caption(
        f"Columns: {', '.join(schema.get('fields', [])[:20])} …  |  "
        f"Rows: {schema.get('count', '??'):,}"
    )
except Exception as e:
    st.warning(f"Could not load /schema ({e})")

numeric_fields = schema.get("numeric_fields", [])
COL2LBL, LBL2COL = build_label_maps(numeric_fields)

default_vars = [c for c in ["technical_average","environmental_average","LCOR-B"] if c in numeric_fields]
if not default_vars:
    default_vars = numeric_fields[:3]

default_labels = [COL2LBL.get(c, c) for c in default_vars]
options_labels = [COL2LBL.get(c, c) for c in numeric_fields]

st.sidebar.markdown("### Variables (AND intersection)")
selected_labels = st.sidebar.multiselect(
    "Select up to 3 variables", 
    options=options_labels, 
    default=default_labels, 
    max_selections=3
)
var_cols = [LBL2COL[lbl] for lbl in selected_labels]

var_cfg = []
for i, (col, lbl) in enumerate(zip(var_cols, selected_labels), start=1):
    with st.sidebar.expander(f"{i}) {lbl}", expanded=True):
        top_pct = st.slider(f"Top X% for {lbl}", 1, 100, 20, 1, key=f"pct_{i}_{col}")
        idx = 0 if default_dir(col) == "Higher is better" else 1
        direction = st.radio(
            f"Preference for {lbl}", 
            ["Higher is better","Lower is better"], 
            index=idx, 
            horizontal=True, 
            key=f"dir_{i}_{col}"
        )
        var_cfg.append(dict(name=col, top_pct=top_pct, higher_is_better=(direction=="Higher is better")))

st.sidebar.markdown("### Size & sampling")
limit   = st.number_input("Max points returned", 1_000, 200_000, 20_000, 1_000)
sample  = st.number_input("Sampling (every n-th row)", 1, 1_000, 100, 1)
point_px = st.slider("Point size (pixels)", 1, 30, 10)

# Color-by-variable (gradient)
st.sidebar.markdown("### Color by variable (gradient)")
if options_labels:
    color_label = st.selectbox("Variable to color by", options=options_labels, index=0)
    color_var = LBL2COL[color_label]
else:
    color_var = None
low_hex  = st.color_picker("Low color",  "#440154")  # purple-ish
high_hex = st.color_picker("High color", "#FDE725")  # yellow-ish
alpha    = st.slider("Opacity (0–255)", 0, 255, 180)

# Optional: bbox toggle
use_bbox = st.sidebar.checkbox("Use viewport bounding box", value=False)

# ---------------------------
# Map state
# ---------------------------
if "view_state" not in st.session_state:
    st.session_state.view_state = pdk.ViewState(latitude=56.1304, longitude=-106.3468, zoom=4, pitch=0)
map_placeholder = st.empty()

# ---------------------------
# Build request payload and fetch
# ---------------------------
payload = {
    "variables": var_cfg,
    "limit": int(limit),
    "sample": int(sample)
}

if use_bbox and isinstance(st.session_state.view_state, pdk.ViewState):
    vs = st.session_state.view_state
    lat_span = max(180 / (2 ** (vs.zoom - 1)), 0.1)
    lon_span = max(360 / (2 ** (vs.zoom - 1)), 0.1)
    payload.update({
        "min_lat": float(vs.latitude - lat_span/2),
        "max_lat": float(vs.latitude + lat_span/2),
        "min_lon": float(vs.longitude - lon_span/2),
        "max_lon": float(vs.longitude + lon_span/2),
    })

df = pd.DataFrame()
if var_cfg:  # only fetch if at least one variable is selected
    try:
        with st.spinner("Filtering on the server…"):
            df = post_filter(api_base, payload)
        df = coerce_coords(df)
        st.success(f"Showing {len(df):,} points (intersection of selected percentiles)")
    except Exception as e:
        st.error(f"Request failed: {e}")
        df = pd.DataFrame()
else:
    st.info("Select at least one variable to begin.")

# ---------------------------
# Color mapping (gradient)
# ---------------------------
fallback_color = [160, 160, 160, alpha]  # neutral gray with chosen opacity
if not df.empty:
    c0 = hex_to_rgb(low_hex)
    c1 = hex_to_rgb(high_hex)

    if color_var and color_var in df.columns:
        v = pd.to_numeric(df[color_var], errors="coerce")
        if v.notna().any():
            q_low, q_high = v.quantile(0.05), v.quantile(0.95)
            if q_low == q_high:
                t = 0.5
                mid = [lerp(c0[0], c1[0], t), lerp(c0[1], c1[1], t), lerp(c0[2], c1[2], t), alpha]
                df["color"] = [mid] * len(df)
            else:
                v_norm = (v - q_low) / max(q_high - q_low, 1e-12)
                v_norm = v_norm.clip(0, 1)
                df["color"] = v_norm.apply(lambda t: [
                    lerp(c0[0], c1[0], t),
                    lerp(c0[1], c1[1], t),
                    lerp(c0[2], c1[2], t),
                    alpha
                ])
        else:
            st.warning(f"`{COL2LBL.get(color_var, color_var)}` has no numeric values to color by; using gray.")
            df["color"] = [fallback_color] * len(df)
    else:
        if color_var:
            st.warning(f"`{COL2LBL.get(color_var, color_var)}` not found in returned data. Ensure the API includes this column. Using gray.")
        df["color"] = [fallback_color] * len(df)

# ---------------------------
# >>> Tooltip formatting to 3 decimals <<<
# ---------------------------
# We keep numeric columns unchanged for calculations/positions, but add formatted copies for the tooltip.
if not df.empty:
    # lat/lon formatted
    if "latitude" in df.columns:
        df["__lat_fmt"] = pd.to_numeric(df["latitude"], errors="coerce").round(3)
    if "longitude" in df.columns:
        df["__lon_fmt"] = pd.to_numeric(df["longitude"], errors="coerce").round(3)

    # variables shown in tooltip (selected + color_var if not already included)
    fmt_targets = set(var_cols)
    if color_var and color_var not in fmt_targets:
        fmt_targets.add(color_var)

    for col in fmt_targets:
        if col in df.columns:
            df[f"__fmt__{col}"] = pd.to_numeric(df[col], errors="coerce").round(3)

# ---------------------------
# Draw with pydeck (WebGL)
# ---------------------------
if not df.empty and {"latitude","longitude"}.issubset(df.columns):
    if not use_bbox and not df[["latitude","longitude"]].isna().all().any():
        center_lat, center_lon = float(df["latitude"].median()), float(df["longitude"].median())
        st.session_state.view_state.latitude = center_lat
        st.session_state.view_state.longitude = center_lon

    layer = pdk.Layer(
        "ScatterplotLayer",
        df,
        get_position="[longitude, latitude]",
        get_radius=1,
        radius_min_pixels=int(point_px),
        radius_max_pixels=int(point_px),
        get_fill_color="color",
        pickable=True,
        opacity=0.7,
    )

    # Tooltip (uses the formatted fields)
    tooltip_html = "<b>lat:</b> {__lat_fmt} <br/> <b>lon:</b> {__lon_fmt} <br/>"
    for lbl in selected_labels:
        raw = LBL2COL.get(lbl, lbl)
        fmt_key = f"__fmt__{raw}"
        tooltip_html += f"<b>{lbl}:</b> {{{fmt_key}}}<br/>"
    if color_var and color_var not in var_cols:
        color_lbl = COL2LBL.get(color_var, color_var)
        tooltip_html += f"<b>{color_lbl}:</b> {{__fmt__{color_var}}}<br/>"

    tooltip = {
        "html": tooltip_html,
        "style": {"backgroundColor": "steelblue", "color": "white"}
    }

    r = pdk.Deck(
        layers=[layer],
        initial_view_state=st.session_state.view_state,
        map_style="mapbox://styles/mapbox/light-v10",
        tooltip=tooltip,
        height=650,
    )

    st.session_state.view_state = r.initial_view_state
    map_placeholder.pydeck_chart(r)

# ---------------------------
# Data preview
# ---------------------------
with st.expander("Preview (first 200 rows)"):
    st.dataframe(df.head(200))
