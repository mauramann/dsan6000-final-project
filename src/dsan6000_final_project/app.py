"""
app.py

Interactive Streamlit + DuckDB + PyDeck dashboard reading partitioned Parquet
directly from your shared cross-account S3 bucket.
"""

import duckdb
import pandas as pd
import pydeck as pdk
import streamlit as st

st.set_page_config(
    page_title="ACLED Conflict Hotspots & Forecasts",
    page_icon="🌍",
    layout="wide",
)

# Replace 'acled-group-project-2026' with your shared bucket name
BUCKET_NAME = "acled-group-project-2026"
S3_HOTSPOTS = f"s3://{BUCKET_NAME}/dashboard/hotspots_h3.parquet/*/*/*.parquet"
S3_FORECASTS = f"s3://{BUCKET_NAME}/dashboard/regional_forecasts.parquet/*.parquet"

REGION_VIEWS = {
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


@st.cache_resource
def get_duckdb_conn() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("INSTALL aws; LOAD aws;")
    # Picks up EC2 IAM role or local ~/.aws/credentials automatically
    con.execute("CALL load_aws_credentials();")
    return con


con = get_duckdb_conn()

st.title("ACLED Violence Hotspots & Regional Forecasts")
st.caption(
    "Precision-weighted H3 hexagonal hotspots (30-day rolling Getis-Ord Gi* z-scores) "
    "paired with NLP-classified regional event forecasts."
)

# --- Sidebar Filters ---
st.sidebar.header("Filter Controls")

try:
    regions = con.execute(
        f"SELECT DISTINCT region FROM read_parquet('{S3_HOTSPOTS}', hive_partitioning=true) "
        f"WHERE region IS NOT NULL ORDER BY 1"
    ).df()["region"].tolist()
except Exception as exc:
    st.error(
        f"Could not read Parquet files from `{S3_HOTSPOTS}`. "
        f"Verify your bucket name, cross-account bucket policy, and EC2 IAM permissions.\n\nDetails: {exc}"
    )
    st.stop()

if not regions:
    st.warning("No regions found in the S3 hotspots dataset.")
    st.stop()

selected_region = st.sidebar.selectbox("Region", regions)

years = con.execute(f"""
    SELECT DISTINCT year
    FROM read_parquet('{S3_HOTSPOTS}', hive_partitioning=true)
    WHERE region = '{selected_region}'
    ORDER BY year
""").df()["year"].tolist()

selected_year = st.sidebar.selectbox("Year", years, index=len(years) - 1)

dates = con.execute(f"""
    SELECT DISTINCT date
    FROM read_parquet('{S3_HOTSPOTS}', hive_partitioning=true)
    WHERE year = {selected_year} AND region = '{selected_region}'
    ORDER BY date
""").df()["date"].tolist()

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
    step=0.1,
    help="Gi* >= 1.96 indicates statistically significant spatial clustering at the 95% confidence level.",
)

extrude_3d = st.sidebar.checkbox("3D Hexagon Extrusion (by 30d Events)", value=True)


@st.cache_data(ttl=3600)
def load_hex_slice(region: str, year: int, target_date: str, z_thresh: float) -> pd.DataFrame:
    query = f"""
        SELECT
            h3_hex,
            country,
            ROUND(events_30d, 1) AS events_30d,
            ROUND(fatalities_30d, 1) AS fatalities_30d,
            ROUND(gi_star_zscore, 2) AS gi_star_zscore
        FROM read_parquet('{S3_HOTSPOTS}', hive_partitioning=true)
        WHERE year = {year}
          AND region = '{region}'
          AND date = DATE '{target_date}'
          AND gi_star_zscore >= {z_thresh}
    """
    return con.execute(query).df()


df_hex = load_hex_slice(selected_region, int(selected_year), str(selected_date), float(min_z))

# --- KPI Summary Row ---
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

# --- Main Split View: Map + Forecast Chart ---
col_map, col_chart = st.columns([2, 1])

with col_map:
    st.subheader(f"Hotspot Map — {selected_region} ({selected_date})")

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

        lat, lon, zoom = REGION_VIEWS.get(selected_region, (15.0, 20.0, 3.0))
        view_state = pdk.ViewState(
            latitude=lat,
            longitude=lon,
            zoom=zoom,
            pitch=35 if extrude_3d else 0,
        )

        st.pydeck_chart(
            pdk.Deck(
                layers=[layer],
                initial_view_state=view_state,
                tooltip={
                    "html": (
                        "<b>Country:</b> {country}<br/>"
                        "<b>H3 Index:</b> {h3_hex}<br/>"
                        "<b>30d Weighted Events:</b> {events_30d}<br/>"
                        "<b>30d Weighted Fatalities:</b> {fatalities_30d}<br/>"
                        "<b>Gi* Z-Score:</b> {gi_star_zscore}"
                    ),
                    "style": {"backgroundColor": "#1e1e1e", "color": "white"},
                },
            ),
            use_container_width=True,
        )

with col_chart:
    st.subheader("Regional Event Forecasts")
    try:
        df_fc = con.execute(f"""
            SELECT month, predicted_event_type, forecasted_count
            FROM read_parquet('{S3_FORECASTS}')
            WHERE region = '{selected_region}'
            ORDER BY month
        """).df()

        if df_fc.empty:
            st.info(f"No forecast records available for {selected_region}.")
        else:
            st.line_chart(
                df_fc,
                x="month",
                y="forecasted_count",
                color="predicted_event_type",
            )
    except Exception:
        st.info(
            "Forecast Parquet table not found yet at `S3_FORECASTS`. "
            "Once your forecasting job writes to S3, regional trends will appear here."
        )