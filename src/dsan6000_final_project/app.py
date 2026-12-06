"""
app.py

Interactive Streamlit + DuckDB + PyDeck dashboard reading partitioned Parquet
directly from your shared cross-account S3 bucket.
"""

import math
import os
from pathlib import Path

import altair as alt
import duckdb
import pandas as pd
import pydeck as pdk
import streamlit as st
from dotenv import load_dotenv
import h3 

# Load variables from a local .env file
load_dotenv()

st.set_page_config(
    page_title="ACLED Conflict Hotspots & Forecasts",
    page_icon="🌍",
    layout="wide",
)

# --- Data source configuration (override with environment variables) ---
DATA_SOURCE = os.getenv("DATA_SOURCE", "s3").lower()
BUCKET_NAME = os.getenv("BUCKET_NAME", "dsan6000-eb1481")
LOCAL_DATA_DIR = Path(os.getenv("LOCAL_DATA_DIR", "./data/dashboard")).resolve()

if DATA_SOURCE == "local":
    BASE_URI = LOCAL_DATA_DIR.as_posix()
elif DATA_SOURCE == "s3":
    BASE_URI = f"s3://{BUCKET_NAME}/dashboard"
else:
    st.error(f"DATA_SOURCE must be 's3' or 'local', got '{DATA_SOURCE}'.")
    st.stop()

S3_HOTSPOTS = f"{BASE_URI}/hotspots_h3.parquet/*/*/*.parquet"
S3_HISTORY = f"{BASE_URI}/monthly_forecast_data.parquet"  # actual + NLP monthly counts
S3_FORECASTS = f"{BASE_URI}/final_forecasts.parquet"  # next-month forecast

ALL_REGIONS = "All regions"
ALL_COUNTRIES = "All countries"

REGION_VIEWS = {
    ALL_REGIONS: (20.0, 20.0, 1.5),
    "Middle East": (29.0, 42.0, 4.0),
    "Eastern Africa": (4.0, 38.0, 4.0),
    "Western Africa": (11.0, 2.0, 4.0),
    "Northern Africa": (27.0, 13.0, 3.8),
    "Middle Africa": (1.5, 21.0, 4.0),
    "Southern Africa": (-25.0, 25.0, 4.2),
    "South Asia": (23.0, 79.0, 4.0),
    "Southeast Asia": (11.0, 106.0, 4.0),
    "Eastern Europe": (49.0, 32.0, 4.3),
    "South America": (-13.0, -60.0, 3.3),
    "Central America": (15.0, -87.0, 4.8),
}

HAS_H3=True


@st.cache_resource
def get_duckdb_conn() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    if DATA_SOURCE == "s3":
        con.execute("INSTALL httpfs; LOAD httpfs;")
        con.execute("INSTALL aws; LOAD aws;")
        # Picks up the EC2 IAM role, env vars, or ~/.aws credentials via the AWS credential chain.
        # Set AWS_PROFILE to use a named profile; AWS_DEFAULT_REGION to force a region.
        profile = os.getenv("AWS_PROFILE", "").replace("'", "")
        region = os.getenv("AWS_DEFAULT_REGION", "").replace("'", "")
        options = ["TYPE S3", "PROVIDER credential_chain"]
        if profile:
            options += ["CHAIN 'config'", f"PROFILE '{profile}'"]
        if region:
            options.append(f"REGION '{region}'")
        con.execute(f"CREATE OR REPLACE SECRET s3_cfg ({', '.join(options)})")
    return con


con = get_duckdb_conn()

st.title("ACLED Conflict Hotspots & Regional Forecasts")
st.caption(
    "Precision-weighted H3 hexagonal hotspots (30-day rolling Getis-Ord Gi* z-scores) "
    "paired with NLP-classified regional event forecasts."
)

# --- Sidebar Filters ---
st.sidebar.header("Filter Controls")
st.sidebar.caption(
    f"Data source: **{DATA_SOURCE}** (`{BASE_URI}`)"
)



def check_source(uri: str, hive: bool = False) -> tuple[bool, str]:
    """Return (readable, error message) for a Parquet path/glob."""
    try:
        con.execute(
            f"SELECT 1 FROM read_parquet('{uri}', hive_partitioning={str(hive).lower()}) LIMIT 1"
        ).fetchone()
        return True, ""
    except Exception as exc:  # missing files, bad credentials, etc.
        return False, str(exc)


has_hotspots, hotspots_err = check_source(S3_HOTSPOTS, hive=True)
has_history, history_err = check_source(S3_HISTORY)
has_forecasts, forecasts_err = check_source(S3_FORECASTS)

# Region list: hotspots if available, otherwise the forecast datasets
if has_hotspots:
    region_src = f"read_parquet('{S3_HOTSPOTS}', hive_partitioning=true)"
elif has_history:
    region_src = f"read_parquet('{S3_HISTORY}')"
elif has_forecasts:
    region_src = f"read_parquet('{S3_FORECASTS}')"
else:
    st.error(
        "No dashboard data could be read. "
        + (
            "Verify your bucket name, bucket policy, and AWS credentials/IAM permissions."
            if DATA_SOURCE == "s3"
            else f"Check that `{BASE_URI}` contains the Parquet files (see README / aws s3 sync)."
        )
        + f"\n\nHotspots: {hotspots_err}\n\nHistory: {history_err}\n\nForecasts: {forecasts_err}"
    )
    st.stop()

regions = con.execute(
    f"SELECT DISTINCT region FROM {region_src} WHERE region IS NOT NULL ORDER BY 1"
).df()["region"].tolist()

if not regions:
    st.warning("No regions found in the dataset.")
    st.stop()

selected_region = st.sidebar.selectbox("Region", [ALL_REGIONS] + regions, index=0)
is_all = selected_region == ALL_REGIONS

# Hotspot-only controls
if has_hotspots:
    years = con.execute(f"""
        SELECT DISTINCT year
        FROM read_parquet('{S3_HOTSPOTS}', hive_partitioning=true)
        {"" if is_all else "WHERE region = ?"}
        ORDER BY year
    """, [] if is_all else [selected_region]).df()["year"].tolist()

    selected_year = st.sidebar.selectbox("Year", years, index=len(years) - 1)

    countries = con.execute(f"""
        SELECT DISTINCT country
        FROM read_parquet('{S3_HOTSPOTS}', hive_partitioning=true)
        WHERE year = {int(selected_year)} AND country IS NOT NULL
          {"" if is_all else "AND region = ?"}
        ORDER BY country
    """, [] if is_all else [selected_region]).df()["country"].tolist()

    selected_country = st.sidebar.selectbox("Country", [ALL_COUNTRIES] + countries, index=0)

    dates = con.execute(f"""
        SELECT DISTINCT date
        FROM read_parquet('{S3_HOTSPOTS}', hive_partitioning=true)
        WHERE year = {int(selected_year)} {"" if is_all else "AND region = ?"}
        ORDER BY date
    """, [] if is_all else [selected_region]).df()["date"].tolist()

    selected_date = st.sidebar.select_slider(
        "30-Day Window Ending",
        options=dates,
        value=dates[-1],
    )

    min_z = st.sidebar.slider(
        "Minimum Hotspot Z-Score (Gi*)",
        min_value=-2.0,
        max_value=6.0,
        value=1.96,
        step=0.01,
        format="%.2f",
        help="Gi* >= 1.96 indicates statistically significant spatial clustering at the 95% confidence level.",
    )
    st.sidebar.caption(
        "Z-score = how many standard deviations a hexagon's neighborhood is above the average "
        "for that day (worldwide). **1.96** ≈ significant (95%), **2.58** ≈ strong (99%), "
        "**3.29+** ≈ very strong. Raise it to see only the main clusters. Colors cap at 6."
    )   

    extrude_3d = st.sidebar.checkbox("3D Hexagon Extrusion (by 30d Events)", value=True)

    auto_zoom = st.sidebar.checkbox(
        "Auto-zoom to hexagons",
        value=HAS_H3,
        disabled=not HAS_H3,
        help="Centers and zooms the map on the hexagons currently shown."
        if HAS_H3
        else "Install the `h3` package (uv add h3) to enable auto-zoom.",
    )


@st.cache_data(ttl=3600)
def load_hex_slice(
    region: str, year: int, target_date: str, z_thresh: float, country: str = ALL_COUNTRIES
) -> pd.DataFrame:
    region_sql = "" if region == ALL_REGIONS else "AND region = ?"
    country_sql = "" if country == ALL_COUNTRIES else "AND country = ?"
    params = (
        [target_date]
        + ([] if region == ALL_REGIONS else [region])
        + ([] if country == ALL_COUNTRIES else [country])
    )
    query = f"""
        SELECT
            h3_hex,
            region,
            country,
            ROUND(events_30d, 1) AS events_30d,
            ROUND(fatalities_30d, 1) AS fatalities_30d,
            ROUND(gi_star_zscore, 2) AS gi_star_zscore
        FROM read_parquet('{S3_HOTSPOTS}', hive_partitioning=true)
        WHERE year = {year}
          AND date = CAST(? AS DATE)
          AND gi_star_zscore >= {z_thresh}
          {region_sql}
          {country_sql}
    """
    return con.execute(query, params).df()


def view_for_hexagons(hex_ids, pitch: float) -> pdk.ViewState | None:
    """Center/zoom the map on the bounding box of the given H3 cells (approximate)."""
    lats, lons = [], []
    for cell in hex_ids:
        try:
            lat, lon = h3.cell_to_latlng(cell)
        except Exception:
            continue
        lats.append(lat)
        lons.append(lon)
    if not lats:
        return None
    lat_span = max(max(lats) - min(lats), 0.3)
    lon_span = max(max(lons) - min(lons), 0.3)
    # ~900x500 px viewport, deck.gl 512px world tiles, ~30% padding around the hexagons
    zoom = min(math.log2(480 / lon_span), math.log2(270 / lat_span))
    zoom = max(1.2, min(9.0, zoom))
    return pdk.ViewState(
        latitude=(max(lats) + min(lats)) / 2,
        longitude=(max(lons) + min(lons)) / 2,
        zoom=zoom,
        pitch=pitch,
    )


@st.cache_data(ttl=3600)
def load_history(region: str) -> pd.DataFrame:
    """Actual and NLP-classified monthly counts (monthly_forecast_data.parquet)."""
    if region == ALL_REGIONS:
        return con.execute(
            f"""
            SELECT month, event_type,
                   SUM(actual_count) AS actual_count,
                   SUM(nlp_count) AS nlp_count
            FROM read_parquet('{S3_HISTORY}')
            GROUP BY month, event_type
            ORDER BY month
            """
        ).df()
    return con.execute(
        f"""
        SELECT month, event_type, actual_count, nlp_count
        FROM read_parquet('{S3_HISTORY}')
        WHERE region = ?
        ORDER BY month
        """,
        [region],
    ).df()


@st.cache_data(ttl=3600)
def load_forecast(region: str) -> pd.DataFrame:
    """Next-month forecast per event type (final_forecasts.parquet)."""
    if region == ALL_REGIONS:
        df = con.execute(
            f"""
            SELECT month, event_type, SUM(predicted_count) AS predicted_count
            FROM read_parquet('{S3_FORECASTS}')
            GROUP BY month, event_type
            ORDER BY event_type
            """
        ).df()
        total = df.groupby("month")["predicted_count"].transform("sum")
        df["predicted_regional_total"] = total
        df["predicted_share"] = (df["predicted_count"] / total.where(total > 0)).fillna(0)
        return df
    return con.execute(
        f"""
        SELECT month, event_type, predicted_count, predicted_regional_total, predicted_share
        FROM read_parquet('{S3_FORECASTS}')
        WHERE region = ?
        ORDER BY event_type
        """,
        [region],
    ).df()


# --- Hotspot section (only when hotspot data is available) ---
if has_hotspots:
    df_hex = load_hex_slice(
        selected_region, int(selected_year), str(selected_date)[:10], float(min_z), selected_country
    )

    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Active Hotspot Hexagons", f"{len(df_hex):,}")
    kpi2.metric(
        "Precision-Weighted Events (30d)",
        f"{df_hex['events_30d'].sum():,.1f}" if not df_hex.empty else "0.0",
    )
    kpi3.metric(
        "Precision-Weighted Fatalities (30d)",
        f"{df_hex['fatalities_30d'].sum():,.1f}" if not df_hex.empty else "0.0",
    )

    map_title = selected_region if selected_country == ALL_COUNTRIES else f"{selected_country}, {selected_region}"
    st.subheader(f"Hotspot Map — {map_title} ({str(selected_date)[:10]})")

    if df_hex.empty:
        st.info("No hexagons exceed the selected Z-score threshold for this date.")
    else:
        df_hex["fill_r"] = 255
        df_hex["fill_g"] = (255 - (df_hex["gi_star_zscore"].clip(0, 6) / 6.0 * 220)).astype(int)
        df_hex["fill_b"] = 30

        layer = pdk.Layer(
            "H3HexagonLayer",
            data=df_hex,
            pickable=True,
            stroked=True,
            filled=True,
            extruded=extrude_3d,
            get_hexagon="h3_hex",
            get_fill_color="[fill_r, fill_g, fill_b, 190]",
            get_line_color=[30, 30, 30, 120],
            get_elevation="events_30d",
            elevation_scale=500,
        )

        pitch = 35 if extrude_3d else 0
        view_state = view_for_hexagons(df_hex["h3_hex"], pitch) if (auto_zoom and HAS_H3) else None
        if view_state is None:
            lat, lon, zoom = REGION_VIEWS.get(selected_region, (15.0, 20.0, 3.0))
            view_state = pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom, pitch=pitch)

        st.pydeck_chart(
            pdk.Deck(
                layers=[layer],
                initial_view_state=view_state,
                tooltip={
                    "html": (
                        "<b>Region:</b> {region}<br/>"
                        "<b>Country:</b> {country}<br/>"
                        "<b>H3 Index:</b> {h3_hex}<br/>"
                        "<b>30d Weighted Events:</b> {events_30d}<br/>"
                        "<b>30d Weighted Fatalities:</b> {fatalities_30d}<br/>"
                        "<b>Gi* Z-Score:</b> {gi_star_zscore}"
                    ),
                    "style": {"backgroundColor": "#1e1e1e", "color": "white"},
                },
            ),
            width="stretch",
        )
else:
    st.info(
        f"Hotspot data not found at `{S3_HOTSPOTS}`; showing forecasts only."
    )

# --- Forecast section ---
st.subheader(f"Regional Event Forecasts — {selected_region}")

df_fc = load_forecast(selected_region) if has_forecasts else pd.DataFrame()
df_hist = load_history(selected_region) if has_history else pd.DataFrame()

if not has_forecasts:
    st.info(f"Forecast file not found at `{S3_FORECASTS}`.")
elif df_fc.empty:
    st.info(f"No forecast records available for {selected_region}.")
else:
    fc_month = df_fc["month"].max()
    m1, m2 = st.columns(2)
    m1.metric("Forecast Month", f"{fc_month:%B %Y}")
    m2.metric("Predicted Events (all types)", f"{df_fc['predicted_count'].sum():,.0f}")

col_line, col_bar = st.columns([3, 2])

with col_line:
    st.markdown("**Monthly events: history and forecast**")
    show_nlp = st.checkbox(
        "Overlay NLP-classified counts",
        value=False,
        help="Adds dotted lines showing how many events the NLP classifier assigned to each type, "
        "next to the actual counts.",
    )
    if not has_history:
        st.info(f"History file not found at `{S3_HISTORY}`.")
    elif df_hist.empty:
        st.info(f"No historical records available for {selected_region}.")
    else:
        actual = (
            df_hist[["month", "event_type", "actual_count"]]
            .rename(columns={"actual_count": "count"})
            .assign(series="Actual")
        )
        hist = actual
        if show_nlp:
            nlp = (
                df_hist[["month", "event_type", "nlp_count"]]
                .rename(columns={"nlp_count": "count"})
                .assign(series="NLP-classified")
            )
            hist = pd.concat([actual, nlp], ignore_index=True)

        series_domain = ["Actual", "NLP-classified"]
        x = alt.X("month:T", title="Month")
        y = alt.Y("count:Q", title="Events per month")
        color = alt.Color("event_type:N", title="Event type")
        dash = alt.StrokeDash(
            "series:N",
            title="Series",
            scale=alt.Scale(domain=series_domain, range=[[1, 0], [2, 3]]),
            legend=alt.Legend() if show_nlp else None,
        )
        opacity = alt.Opacity(
            "series:N",
            scale=alt.Scale(domain=series_domain, range=[1.0, 0.65]),
            legend=None,
        )

        layers = [
            alt.Chart(hist)
            .mark_line()
            .encode(
                x=x,
                y=y,
                color=color,
                strokeDash=dash,
                opacity=opacity,
                tooltip=["month:T", "event_type:N", "series:N", "count:Q"],
            )
        ]

        if has_forecasts and not df_fc.empty:
            fc_pts = df_fc.rename(columns={"predicted_count": "count"})[["month", "event_type", "count"]]
            last_actual = actual[actual["month"] == actual["month"].max()][["month", "event_type", "count"]]
            connector = pd.concat([last_actual, fc_pts], ignore_index=True)
            layers.append(
                alt.Chart(connector).mark_line(strokeDash=[6, 4]).encode(x=x, y=y, color=color)
            )
            layers.append(
                alt.Chart(fc_pts)
                .mark_point(size=90, filled=True)
                .encode(x=x, y=y, color=color, tooltip=["month:T", "event_type:N", "count:Q"])
            )

        st.altair_chart(
            alt.layer(*layers).properties(height=360),
            width="stretch",
        )
        st.caption(
            "Solid lines: actual monthly counts. Dashed line and dots: next-month forecast."
            + (" Dotted lines: NLP-classified counts." if show_nlp else "")
        )

with col_bar:
    st.markdown("**Forecast by event type**")
    if has_forecasts and not df_fc.empty:
        bar = (
            alt.Chart(df_fc)
            .mark_bar()
            .encode(
                x=alt.X("predicted_count:Q", title="Predicted events"),
                y=alt.Y("event_type:N", sort="-x", title=None),
                color=alt.Color("event_type:N", legend=None),
                tooltip=[
                    alt.Tooltip("event_type:N", title="Event type"),
                    alt.Tooltip("predicted_count:Q", title="Predicted count", format=",.1f"),
                    alt.Tooltip("predicted_share:Q", title="Share of region", format=".1%"),
                ],
            )
            .properties(height=360)
        )
        st.altair_chart(bar, width="stretch")
        st.caption("Hover a bar for its share of the region's predicted total.")