"""Build a 600-ship maritime monitoring dashboard with AIS, predictions, and congestion.

Tech stack:
- Python
- Folium (Leaflet under the hood)
- Pandas

This implementation addresses:
1) Tile policy issues (no blocked OSM usage from local file context)
2) Predicted trajectory rendering and alignment from AIS anchors
3) Visible congestion zones
4) Visual clutter reduction for 600 historical tracks
"""

import json
import os
import math
from typing import Dict, List, Tuple

import folium
import pandas as pd
from folium.plugins import HeatMap, MarkerCluster, MiniMap, AntPath


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AIS_CSV = os.path.join(SCRIPT_DIR, "clean_ais_600_ships.csv")
PREDICTIONS_JSON = os.path.join(SCRIPT_DIR, "predicted_trajectories_218_ships_latlon.json")
OUTPUT_HTML = os.path.join(SCRIPT_DIR, "marine_traffic_map_600_ships.html")

# Rendering/performance knobs for large datasets.
MAX_POINTS_FULL_HISTORY = 120
MAX_POINTS_RECENT_PATH = 80
RECENT_POINTS_PER_SHIP = 55
MAX_HEATMAP_BINS = 12000
MAX_GAP_MINUTES = 25
MAX_JUMP_KM = 35


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
def load_ais_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(
        columns={
            "LAT": "Latitude",
            "LON": "Longitude",
            "BaseDateTime": "Timestamp",
        }
    )

    required = {"MMSI", "VesselName", "Latitude", "Longitude", "Timestamp", "SOG", "COG"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing AIS columns: {sorted(missing)}")

    df = df.dropna(subset=["Latitude", "Longitude", "Timestamp", "MMSI"])
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"])
    df = df.sort_values(["MMSI", "Timestamp"]).reset_index(drop=True)

    print(f"AIS loaded: {len(df):,} rows, {df['MMSI'].nunique()} vessels")
    return df


def load_predictions(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Predictions loaded: {len(data)} vessels")
    return data


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def downsample_track(ship_df: pd.DataFrame, max_points: int) -> List[List[float]]:
    n = len(ship_df)
    if n <= max_points:
        return ship_df[["Latitude", "Longitude"]].values.tolist()

    step = max(1, n // max_points)
    sampled = ship_df.iloc[::step]
    if sampled.index[-1] != ship_df.index[-1]:
        sampled = pd.concat([sampled, ship_df.iloc[[-1]]])
    return sampled[["Latitude", "Longitude"]].values.tolist()


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return 2 * r * math.asin(math.sqrt(a))


def split_track_by_gaps(ship_df: pd.DataFrame, max_gap_min: int, max_jump_km: float) -> List[pd.DataFrame]:
    """Split a vessel track into clean segments when time or distance jumps are too large."""
    if ship_df.empty:
        return []

    parts: List[pd.DataFrame] = []
    start_idx = 0
    rows = ship_df.reset_index(drop=True)

    for i in range(1, len(rows)):
        prev = rows.iloc[i - 1]
        cur = rows.iloc[i]

        gap_min = (cur["Timestamp"] - prev["Timestamp"]).total_seconds() / 60.0
        jump_km = haversine_km(prev["Latitude"], prev["Longitude"], cur["Latitude"], cur["Longitude"])

        if gap_min > max_gap_min or jump_km > max_jump_km:
            segment = rows.iloc[start_idx:i]
            if len(segment) >= 2:
                parts.append(segment)
            start_idx = i

    tail = rows.iloc[start_idx:]
    if len(tail) >= 2:
        parts.append(tail)

    return parts


def project_by_sog_cog(anchor: dict, pred_points: List[dict]) -> List[List[float]]:
    """Build a physically plausible future track from last AIS SOG/COG."""
    lat0 = float(anchor["Latitude"])
    lon0 = float(anchor["Longitude"])
    sog = float(anchor.get("SOG", 0) or 0)
    cog = float(anchor.get("COG", 0) or 0)

    coords = [[lat0, lon0]]
    if sog <= 0.05 or not pred_points:
        return coords

    speed_mps = sog * 0.514444
    bearing = math.radians(cog)

    for pt in pred_points:
        t = float(pt.get("t_plus_seconds", 0) or 0)
        if t <= 0:
            continue
        dist_m = speed_mps * t
        dlat = (dist_m * math.cos(bearing)) / 111320.0
        lon_scale = max(0.0001, 111320.0 * math.cos(math.radians(lat0)))
        dlon = (dist_m * math.sin(bearing)) / lon_scale
        coords.append([lat0 + dlat, lon0 + dlon])

    return coords


def get_last_positions(df: pd.DataFrame) -> Dict[int, dict]:
    last_rows = df.groupby("MMSI", as_index=False).tail(1)
    lookup: Dict[int, dict] = {}
    for _, row in last_rows.iterrows():
        lookup[int(row["MMSI"])] = row.to_dict()
    return lookup


def map_bounds_from_positions(pos_lookup: Dict[int, dict]) -> Tuple[List[float], List[float]]:
    lats = [r["Latitude"] for r in pos_lookup.values()]
    lons = [r["Longitude"] for r in pos_lookup.values()]
    return [min(lats), min(lons)], [max(lats), max(lons)]


def prediction_to_coords(anchor_lat: float, anchor_lon: float, pred_points: List[dict]) -> List[List[float]]:
    """Convert prediction output into path coordinates.

    Supports either:
    - Delta output (small offsets around 1e-5): add to anchor
    - Absolute lat/lon output: use directly
    """
    coords = [[anchor_lat, anchor_lon]]
    if not pred_points:
        return coords

    first = pred_points[0]
    lat0 = first.get("lat")
    lon0 = first.get("lon")
    if lat0 is None or lon0 is None:
        return coords

    # Heuristic: tiny magnitudes imply delta values from the anchor point.
    is_delta = abs(lat0) < 1.0 and abs(lon0) < 1.0

    for pt in pred_points:
        lat = pt.get("lat")
        lon = pt.get("lon")
        if lat is None or lon is None:
            continue
        if is_delta:
            coords.append([anchor_lat + lat, anchor_lon + lon])
        else:
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                coords.append([lat, lon])

    return coords


def prediction_is_too_small(coords: List[List[float]], anchor: dict, pred_points: List[dict]) -> bool:
    """Detect predictions that are unrealistically short compared to expected movement."""
    if len(coords) < 2 or not pred_points:
        return True

    end = coords[-1]
    disp_m = haversine_km(coords[0][0], coords[0][1], end[0], end[1]) * 1000.0

    sog = float(anchor.get("SOG", 0) or 0)
    tmax = max(float(p.get("t_plus_seconds", 0) or 0) for p in pred_points)
    expected_m = sog * 0.514444 * tmax

    if expected_m < 20:
        return False
    return disp_m < max(80.0, 0.08 * expected_m)


# -----------------------------------------------------------------------------
# Layer builders
# -----------------------------------------------------------------------------
def build_recent_paths_layer(df: pd.DataFrame) -> folium.FeatureGroup:
    """Default visible layer: recent per-ship path with gap-aware segmentation."""
    layer = folium.FeatureGroup(name="AIS Recent Paths", show=True)
    ship_count = 0

    for mmsi, ship in df.groupby("MMSI"):
        vessel = ship["VesselName"].iloc[0]
        recent_ship = ship.tail(RECENT_POINTS_PER_SHIP)
        segments = split_track_by_gaps(recent_ship, MAX_GAP_MINUTES, MAX_JUMP_KM)

        drew = False
        for seg in segments:
            coords = downsample_track(seg, MAX_POINTS_RECENT_PATH)
            if len(coords) < 2:
                continue
            AntPath(
                locations=coords,
                color="#1565C0",
                pulse_color="#FFFFFF",
                weight=2,
                opacity=0.55,
                dash_array=[15, 30],
                delay=1200,
                tooltip=f"{vessel} ({mmsi}) recent path",
            ).add_to(layer)
            drew = True

        if drew:
            ship_count += 1

    print(f"Recent path layer: {ship_count} ships")
    return layer


def build_full_history_layer(df: pd.DataFrame) -> folium.FeatureGroup:
    """Optional layer: complete day history, hidden by default."""
    layer = folium.FeatureGroup(name="AIS Full History (600 ships)", show=False)

    for mmsi, ship in df.groupby("MMSI"):
        vessel = ship["VesselName"].iloc[0]
        for seg in split_track_by_gaps(ship, MAX_GAP_MINUTES, MAX_JUMP_KM):
            coords = downsample_track(seg, MAX_POINTS_FULL_HISTORY)
            if len(coords) < 2:
                continue
            folium.PolyLine(
                coords,
                color="#1E88E5",
                weight=1,
                opacity=0.18,
                smooth_factor=2.0,
                tooltip=f"{vessel} ({mmsi}) full history",
            ).add_to(layer)

    print(f"Full history layer: {df['MMSI'].nunique()} ships")
    return layer


def build_current_positions_layer(last_positions: Dict[int, dict]) -> folium.FeatureGroup:
    layer = folium.FeatureGroup(name="Current Positions", show=True)
    cluster = MarkerCluster(name="Current Vessel Markers").add_to(layer)

    for mmsi, row in last_positions.items():
        popup_html = (
            f"<b>{row.get('VesselName', 'Unknown')}</b><br>"
            f"MMSI: {mmsi}<br>"
            f"Speed (SOG): {row.get('SOG', 'N/A')} kn<br>"
            f"Course (COG): {row.get('COG', 'N/A')} deg<br>"
            f"Timestamp: {row.get('Timestamp', 'N/A')}"
        )

        folium.CircleMarker(
            location=[row["Latitude"], row["Longitude"]],
            radius=5,
            color="#B71C1C",
            fill=True,
            fill_color="#E53935",
            fill_opacity=1.0,
            weight=1,
            tooltip=f"{row.get('VesselName', 'Unknown')} ({mmsi})",
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(cluster)

    print(f"Current position layer: {len(last_positions)} markers")
    return layer


def build_predictions_layer(predictions: List[dict], last_positions: Dict[int, dict]) -> folium.FeatureGroup:
    layer = folium.FeatureGroup(name="Predicted Trajectories", show=True)

    matched = 0
    unmatched = 0
    for pred in predictions:
        mmsi = int(pred.get("mmsi", -1))
        if mmsi not in last_positions:
            unmatched += 1
            continue

        anchor = last_positions[mmsi]
        pred_points = pred.get("predicted_path", [])
        coords = prediction_to_coords(anchor["Latitude"], anchor["Longitude"], pred_points)

        # If ML output is too short to be meaningful, fallback to SOG/COG projection.
        if prediction_is_too_small(coords, anchor, pred_points):
            coords = project_by_sog_cog(anchor, pred_points)

        if len(coords) < 2:
            continue

        vessel = pred.get("vessel_name") or anchor.get("VesselName", str(mmsi))

        AntPath(
            locations=coords,
            color="#2E7D32",
            pulse_color="#76FF03",
            weight=4,
            opacity=0.92,
            dash_array=[15, 30],
            delay=600,
            tooltip=f"{vessel} ({mmsi}) predicted path",
        ).add_to(layer)

        folium.CircleMarker(
            location=coords[-1],
            radius=4,
            color="#1B5E20",
            fill=True,
            fill_color="#43A047",
            fill_opacity=1.0,
            tooltip=f"{vessel} ({mmsi}) predicted endpoint",
        ).add_to(layer)

        matched += 1

    print(f"Prediction layer: {matched} matched, {unmatched} unmatched")
    return layer


def build_congestion_layer(df: pd.DataFrame) -> folium.FeatureGroup:
    """Show congestion zones from spatial density bins so it is visible and fast."""
    layer = folium.FeatureGroup(name="Congestion Zones", show=True)

    # Bin points to reduce noise and compute local density.
    bins = (
        df.assign(lat_bin=df["Latitude"].round(2), lon_bin=df["Longitude"].round(2))
        .groupby(["lat_bin", "lon_bin"], as_index=False)
        .size()
        .rename(columns={"size": "weight"})
    )

    if len(bins) > MAX_HEATMAP_BINS:
        bins = bins.nlargest(MAX_HEATMAP_BINS, "weight")

    # Normalize weights for a stable heatmap scale.
    max_w = float(bins["weight"].max()) if not bins.empty else 1.0
    heat_data = bins[["lat_bin", "lon_bin", "weight"]].values.tolist()
    HeatMap(
        heat_data,
        name="Congestion Density Heatmap",
        radius=25,
        blur=20,
        min_opacity=0.4,
        max_val=float(max_w) if max_w else 1.0,
        gradient={"0.2": "#4FC3F7", "0.45": "#66BB6A", "0.7": "#FFA726", "1.0": "#E53935"},
    ).add_to(layer)

    print(f"Congestion layer: {len(heat_data):,} density bins")
    return layer


def build_risk_placeholder_layer() -> folium.FeatureGroup:
    """Integration-ready placeholder for Person 2 collision risk output."""
    return folium.FeatureGroup(name="Risk Layer (Pending Person 2)", show=False)


# -----------------------------------------------------------------------------
# UI widgets
# -----------------------------------------------------------------------------
def add_reliable_tiles(map_obj: folium.Map) -> None:
    """Avoid OSM blocked tiles by using providers suitable for direct web use.

    Note: OSM standard tiles can block file:// usage due missing referer.
    """
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        name="CARTO Light",
        overlay=False,
        control=True,
    ).add_to(map_obj)

    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        name="CARTO Dark",
        overlay=False,
        control=True,
    ).add_to(map_obj)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri",
        name="Esri Satellite",
        overlay=False,
        control=True,
    ).add_to(map_obj)

    mapbox_token = os.getenv("MAPBOX_TOKEN", "").strip()
    if mapbox_token:
        folium.TileLayer(
            tiles=(
                "https://api.mapbox.com/styles/v1/mapbox/navigation-day-v1/tiles/"
                "256/{z}/{x}/{y}@2x?access_token=" + mapbox_token
            ),
            attr="&copy; Mapbox &copy; OpenStreetMap contributors",
            name="Mapbox Navigation",
            overlay=False,
            control=True,
        ).add_to(map_obj)


def add_legend(map_obj: folium.Map) -> None:
    legend_html = """
    <div style="
        position: fixed;
        bottom: 22px;
        left: 22px;
        z-index: 9999;
        background: #ffffff;
        border: 1px solid #d0d0d0;
        border-radius: 8px;
        padding: 10px 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.20);
        font-family: Arial, sans-serif;
        font-size: 12px;
        line-height: 1.65;
        max-width: 250px;
    ">
      <div style="font-weight:700; margin-bottom:6px;">Marine Layer Legend</div>
    <div><span style="color:#1565C0; font-weight:700;">━━</span> AIS recent history (gap-aware)</div>
      <div><span style="color:#1E88E5; font-weight:700;">━━</span> AIS full history</div>
      <div><span style="color:#E53935; font-size:14px;">●</span> Current ship position</div>
      <div><span style="color:#2E7D32; font-weight:700;">╌╌╌</span> Predicted path</div>
      <div><span style="color:#43A047; font-size:14px;">●</span> Predicted endpoint</div>
      <div><span style="color:#E53935; font-weight:700;">▩</span> Congestion hotspot</div>
      <div style="margin-top:6px; color:#666;">Tip: keep Full History off until needed.</div>
    </div>
    """
    map_obj.get_root().html.add_child(folium.Element(legend_html))


def add_header(map_obj: folium.Map) -> None:
    header_html = """
    <div style="
        position: fixed;
        top: 10px;
        left: 50%;
        transform: translateX(-50%);
        z-index: 9999;
        background: rgba(255,255,255,0.96);
        border: 1px solid #d0d0d0;
        border-radius: 8px;
        padding: 10px 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.20);
        font-family: Arial, sans-serif;
        text-align: center;
        min-width: 360px;
    ">
      <div style="font-size:16px; font-weight:700; color:#0D47A1;">Marine Traffic Monitoring Dashboard</div>
      <div style="font-size:11px; color:#555; margin-top:2px;">600 ships | AIS history | current positions | ML predictions</div>
    </div>
    """
    map_obj.get_root().html.add_child(folium.Element(header_html))


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def build_dashboard() -> None:
    print("Building integrated 600-ship dashboard...")

    df = load_ais_data(AIS_CSV)
    predictions = load_predictions(PREDICTIONS_JSON)
    last_positions = get_last_positions(df)

    # Base map with no default OSM tile to avoid referer-block issues.
    m = folium.Map(location=[df["Latitude"].mean(), df["Longitude"].mean()], tiles=None, zoom_start=5)

    # Reliable tile providers and optional Mapbox support.
    add_reliable_tiles(m)

    # Fit to all vessel current positions.
    sw, ne = map_bounds_from_positions(last_positions)
    m.fit_bounds([sw, ne], padding=(25, 25))

    # Add core and integration-ready layers.
    build_recent_paths_layer(df).add_to(m)
    build_full_history_layer(df).add_to(m)
    build_current_positions_layer(last_positions).add_to(m)
    build_predictions_layer(predictions, last_positions).add_to(m)
    build_congestion_layer(df).add_to(m)
    build_risk_placeholder_layer().add_to(m)

    # Controls and UI polish.
    folium.LayerControl(collapsed=False).add_to(m)
    MiniMap(toggle_display=True, position="bottomright").add_to(m)
    add_header(m)
    add_legend(m)

    m.save(OUTPUT_HTML)
    print(f"Dashboard saved: {OUTPUT_HTML}")


if __name__ == "__main__":
    build_dashboard()
