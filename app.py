# app.py
# Run with: streamlit run app.py

import re
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Lebanon Demographics and Recycling", layout="wide")

# ---------- Utils ----------
def normalise_pct(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    looks_fraction = (len(valid) > 0) and (valid.between(0, 1).mean() > 0.8) and (valid.max() <= 1.05)
    if looks_fraction:
        s = s * 100
    return s

def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"\s+", " ", c).strip() for c in df.columns]
    return df

def pick(cols, target_name, alt_names=None):
    if alt_names is None:
        alt_names = []
    candidates = [target_name] + alt_names
    norm = lambda x: re.sub(r"\s+", " ", str(x)).strip().lower()
    ncols = {norm(c): c for c in cols}
    for cand in candidates:
        key = norm(cand)
        if key in ncols:
            return ncols[key]
    raise KeyError(f"Column not found: tried {candidates}")

def repair_gender(df: pd.DataFrame, col_w: str, col_m: str):
    w = pd.to_numeric(df[col_w], errors="coerce")
    m = pd.to_numeric(df[col_m], errors="coerce")
    tot = w + m
    counts_mask = (w > 100) | (m > 100) | (tot > 110) | ((tot > 0) & (tot < 90))
    both_zero = (w.fillna(0) == 0) & (m.fillna(0) == 0)
    w2 = w.copy(); m2 = m.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        w2[counts_mask] = w[counts_mask] / tot[counts_mask] * 100
        m2[counts_mask] = m[counts_mask] / tot[counts_mask] * 100
    w2[both_zero] = np.nan; m2[both_zero] = np.nan
    return w2, m2

def tidy_area(uri):
    if isinstance(uri, str) and "/" in uri:
        return uri.rsplit("/", 1)[-1].replace("_", " ")
    return uri

@st.cache_data(show_spinner=False)
def load_and_prepare(demo_file, trash_file):
    demo_raw = pd.read_csv(demo_file)
    trash_raw = pd.read_csv(trash_file)

    demo = clean_columns(demo_raw)
    trash = clean_columns(trash_raw)

    town_d    = pick(demo.columns, "Town", ["town name", "municipality", "Locality", "Village"])
    youth_c   = pick(demo.columns, "Percentage of Youth - 15-24 years",
                     ["Youth %", "Youth percent", "Pct Youth 15-24"])
    elder_c   = pick(demo.columns, "Percentage of Eldelry - 65 or more years",
                     ["Percentage of Elderly - 65 or more years", "Elderly %", "Elderly percent", "Pct 65+"])
    women_c   = pick(demo.columns, "Percentage of Women", ["Women %", "Female %"])
    men_c     = pick(demo.columns, "Percentage of Men", ["Men %", "Male %"])

    try:
        ref_area_c = pick(demo.columns, "refArea", ["ref area", "AreaName", "Area", "Governorate", "Gov"])
    except KeyError:
        ref_area_c = None

    rec_c      = pick(trash.columns, "Existence of waste sorting and recycling - exists",
                      ["Recycling", "Waste sorting exists", "Recycling exists", "Has recycling"])
    sew_pub_c  = pick(trash.columns, "Existence of sewage network by type - public sewage",
                      ["Public sewage", "Sewage public"])
    sew_sep_c  = pick(trash.columns, "Existence of sewage network by type - septic tank",
                      ["Septic tank", "Sewage septic"])
    sew_open_c = pick(trash.columns, "Existence of sewage network by type - open-pit",
                      ["Open pit", "Sewage open pit"])

    demo["Youth_pct"]   = normalise_pct(demo[youth_c])
    demo["Elderly_pct"] = normalise_pct(demo[elder_c])
    demo["Women_pct"], demo["Men_pct"] = repair_gender(demo, women_c, men_c)
    demo["AreaName"] = demo[ref_area_c].apply(tidy_area) if ref_area_c else "All areas"

    trash[rec_c] = pd.to_numeric(trash[rec_c], errors="coerce").fillna(0).clip(0, 1).astype(int)
    trash_small = trash[[pick(trash.columns, "Town", ["town name", "municipality", "Locality", "Village"]),
                         rec_c, sew_pub_c, sew_sep_c, sew_open_c]].copy()
    trash_small.columns = ["Town", "Recycling", "Sew_pub", "Sew_sep", "Sew_open"]

    df = demo[[town_d, "Youth_pct", "Elderly_pct", "AreaName"]].merge(
        trash_small, left_on=town_d, right_on="Town", how="inner"
    )
    df["is_governorate_row"] = df["AreaName"].astype(str).str.contains("Governorate", case=False, na=False)
    return df, town_d

with st.sidebar:
    st.header("Data source")
    data_src = st.radio("Choose source", ["Use bundled CSVs", "Upload CSVs"], index=0)

demo_file = None
trash_file = None

if data_src == "Upload CSVs":
    with st.sidebar:
        demo_file = st.file_uploader("Demographics.csv", type=["csv"])
        trash_file = st.file_uploader("Trash.csv", type=["csv"])
    if not demo_file or not trash_file:
        st.info("Upload both CSV files or switch to 'Use bundled CSVs'.")
        st.stop()
else:
    # use the CSVs that are already in your repo
    demo_file = "Demographics.csv"
    trash_file = "Trash.csv"

df, town_col = load_and_prepare(demo_file, trash_file)

# Global filters
left, right = st.columns([1, 1])
with left:
    govs_present = df["is_governorate_row"].any()
    if govs_present:
        gov_list = sorted(df.loc[df["is_governorate_row"], "AreaName"].dropna().unique().tolist())
        selected_govs = st.multiselect("Filter by governorate", gov_list, default=gov_list)
    else:
        selected_govs = None
        st.write("Governorate field not detected. Showing all areas.")
with right:
    rec_filter = st.selectbox("Filter by recycling presence", ["All towns", "Recycling only", "No recycling"])

df_f = df.copy()
if govs_present and selected_govs:
    df_f = df_f[df_f["AreaName"].isin(selected_govs)]
if rec_filter == "Recycling only":
    df_f = df_f[df_f["Recycling"] == 1]
elif rec_filter == "No recycling":
    df_f = df_f[df_f["Recycling"] == 0]

st.divider()

# =========================
# CHART 1: Top or Lowest towns by youth percent
# =========================
st.subheader("Chart 1. Town ranking by youth percent")

c1, c2, c3 = st.columns([1,1,2])
with c1:
    rank_mode = st.radio("Show", ["Top towns", "Lowest towns"], horizontal=False, index=0)
with c2:
    top_n = st.slider("How many towns", 5, 30, 15)
with c3:
    # Range quantile: keep between lower_q and upper_q
    lower_q, upper_q = st.slider(
        "Keep data between these quantiles (outlier trimming)",
        0.0, 0.999, (0.01, 0.99), step=0.001
    )

if df_f["Youth_pct"].notna().sum() == 0:
    st.warning("No valid Youth percent values after filters.")
else:
    low_cut = df_f["Youth_pct"].quantile(lower_q)
    high_cut = df_f["Youth_pct"].quantile(upper_q)
    trimmed = df_f[df_f["Youth_pct"].between(low_cut, high_cut, inclusive="both")][[town_col, "Youth_pct"]].dropna()

    if trimmed.empty:
        st.info("No towns match the current quantile range.")
    else:
        if rank_mode == "Top towns":
            ranked = trimmed.sort_values("Youth_pct", ascending=False).head(top_n)
        else:
            ranked = trimmed.sort_values("Youth_pct", ascending=True).head(top_n)

        title_suffix = "highest" if rank_mode == "Top towns" else "lowest"
        figA = px.bar(ranked, x=town_col, y="Youth_pct", title=f"Towns with {title_suffix} youth percent")
        figA.update_layout(xaxis_tickangle=-45, yaxis_title="Youth percent")
        st.plotly_chart(figA, use_container_width=True)
        st.caption("Use the range slider to focus on tails or the core distribution. Toggle Top vs Lowest to flip ranking.")

st.divider()

# =========================
# =========================
# =========================
# CHART 2: Recycling rate by sewage type × governorate (heatmap + drilldown)
# =========================
st.subheader("Chart 2. Recycling rate by sewage type and governorate")

# subset to governorate rows if available
gov_df = df_f[df_f["is_governorate_row"]] if df_f["is_governorate_row"].any() else pd.DataFrame()
if gov_df.empty:
    st.info("Governorate information is unavailable. Try adjusting the global filters above.")
else:
    # Build long-form table: for each governorate and sewage type, compute recycling rate
    long_rows = []
    type_map = [("Sew_pub", "Public sewage"), ("Sew_sep", "Septic tank"), ("Sew_open", "Open pit")]
    for col, pretty in type_map:
        sub = df_f[(df_f["is_governorate_row"]) & (df_f[col] == 1)]
        if sub.empty:
            continue
        rate = (sub.groupby("AreaName")["Recycling"].mean().mul(100)).rename("Rate").reset_index()
        rate["Sewage type"] = pretty
        long_rows.append(rate)
    rates = pd.concat(long_rows, ignore_index=True) if long_rows else pd.DataFrame()

    if rates.empty:
        st.info("No towns match the current filters for any sewage type.")
    else:
        # compute governorate overall recycling to show gaps
        gov_overall = (
            df_f[df_f["is_governorate_row"]]
            .groupby("AreaName")["Recycling"].mean().mul(100)
            .rename("Gov overall").reset_index()
        )
        rates = rates.merge(gov_overall, on="AreaName", how="left")
        rates["Gap vs overall"] = rates["Rate"] - rates["Gov overall"]

        # controls
        colA, colB, colC = st.columns([1,1,1])
        with colA:
            metric = st.radio("Cell metric", ["Rate", "Gap vs overall"], index=0, horizontal=False)
        with colB:
            order = st.radio("Governorate order", ["By highest average rate", "Original"], index=0, horizontal=False)
        with colC:
            show_values = st.checkbox("Show values on cells", value=True)

        # pivot to matrix for heatmap
        pivot = rates.pivot_table(index="Sewage type", columns="AreaName", values=metric, aggfunc="mean")

        # order columns by average rate if requested
        if order == "By highest average rate":
            col_order = (
                rates.groupby("AreaName")["Rate"].mean().sort_values(ascending=False).index.tolist()
            )
            pivot = pivot[col_order]

        # Heatmap
        figHM = px.imshow(
            pivot,
            text_auto=".1f" if show_values else False,
            aspect="auto",
            origin="lower",
            title=f"{metric} by sewage type and governorate"
        )
        figHM.update_layout(xaxis_title="Governorate", yaxis_title="Sewage type", coloraxis_colorbar_title=metric)
        st.plotly_chart(figHM, use_container_width=True)

        st.caption("Matrix view lets you compare infrastructure types across regions at a glance. Switch to 'Gap vs overall' to reveal which sewage types over or under-perform relative to each governorate’s baseline.")

        # ----- Drill-down (fixed) -----
st.markdown("#### Drill-down")

c1, c2 = st.columns([1,1])
with c1:
    pick_type = st.selectbox("Sewage type", sorted(rates["Sewage type"].unique().tolist()))
with c2:
    pick_gov = st.selectbox("Governorate", pivot.columns.tolist())

# correct mapping from pretty label -> actual df column
type_to_col = {
    "Public sewage": "Sew_pub",
    "Septic tank": "Sew_sep",
    "Open pit": "Sew_open",
}

col_key = type_to_col.get(pick_type)

if col_key is None or col_key not in df_f.columns:
    st.info("This combination is not available in the current data.")
else:
    town_subset = df_f[
        (df_f["is_governorate_row"]) &
        (df_f["AreaName"] == pick_gov) &
        (df_f[col_key] == 1)
    ].copy()

    if town_subset.empty:
        st.info("No towns for this combination.")
    else:
        town_subset["Recycling label"] = town_subset["Recycling"].map({1: "Yes", 0: "No"})
        st.dataframe(
            town_subset[[town_col, "Recycling label"]].sort_values("Recycling label", ascending=False),
            use_container_width=True
        )

