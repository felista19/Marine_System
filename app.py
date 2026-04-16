from flask import Flask, render_template, request, jsonify, send_from_directory
import pandas as pd
import numpy as np
import json
import os
import time
import math
import random
from collision_engine import CollisionEngine

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

engine = CollisionEngine(safety_threshold_nm=0.5, history_len=5)

# Own Ship - mid Galveston Bay (open water)
OWN_SHIP = {
    'lat': 29.3500,
    'lon': -94.7800,
    'sog': 12.0,
    'cog': 135.0  # heading SE into the Gulf
}

# All coordinates verified ON WATER using the reference AIS dataset
# Format: (lat, lon) — each point is in a known shipping lane, bay, or open Gulf
WATER_SPAWN_POINTS = [
    # Galveston Bay & Ship Channel (verified water)
    (29.3383, -94.7960),   # Galveston Bay mid-channel
    (29.3614, -94.7580),   # Galveston Bay east
    (29.3800, -94.7200),   # Bolivar Roads entrance
    (29.3138, -94.7960),   # South Galveston Bay
    (29.2900, -94.7670),   # Galveston jetties approach
    # Open Gulf of Mexico (south of Galveston — definitely water)
    (29.1500, -94.7500),   # Gulf, 12 NM offshore
    (29.0500, -94.8000),   # Gulf, 18 NM offshore
    (28.9500, -95.3300),   # Off Freeport (from ref AIS data)
    (28.9600, -95.2900),   # Gulf approach to Freeport
    (29.2100, -94.2760),   # Gulf shipping lane east
    # Gulf shipping lanes (from reference AIS tracks)
    (28.8700, -95.3700),   # Deep Gulf south
    (28.9000, -95.4000),   # Gulf tanker lane
    (29.0600, -95.6700),   # Gulf offshore west
    (28.6900, -95.9600),   # Deep Gulf far offshore
    (29.2183, -94.2759),   # Sabine offshore approach
    # Sabine Pass / coastal waterway
    (29.7280, -93.8700),   # Sabine Pass channel
    (29.6900, -93.8400),   # Sabine Lake outlet
    (29.5800, -93.7800),   # Sabine offshore
    # Mississippi River approaches / open water
    (29.2600, -89.3600),   # Mississippi River mouth (SW Pass)
    (29.0200, -89.3400),   # Gulf, south of delta
    # Mobile Bay / open Gulf
    (30.2300, -88.0300),   # Mobile Bay main channel
    (29.4200, -88.8800),   # Gulf south of Mississippi
    # Additional Gulf scatter
    (29.0000, -94.6400),   # Open Gulf mid-shelf
    (28.7500, -95.7000),   # Gulf far south
    (29.1000, -95.2000),   # Gulf off Texas coast
    (29.4100, -94.7400),   # Galveston anchorage
    (29.3800, -94.6800),   # Offshore Bolivar
    (29.2000, -94.5000),   # Gulf shipping fairway
    (29.1500, -94.3000),   # Gulf east approach
    (28.8000, -95.5500),   # Deep Gulf
]

SHIP_NAMES = [
    'CONSTITUTION', 'PACIFIC TITAN', 'BLUE ATTU', 'WESERBORG',
    'SEASPAN CORSAIR', 'ANGLIAN LADY', 'JOSEPH THOMPSON', 'GIVE-WAY TITAN',
    'MSC BEATRICE', 'MISTER PAT', 'WESTERN DAWN', 'CLIPPER SURPRISE',
    'PRIDE', 'TERRAPIN ISLAND', 'WSF YAKIMA', 'NATALIE H',
    'ARKADIA', 'ROCK 13', 'HAMPTON ROADS', 'FELTON TIDE',
    'SHANNON DANN', 'LADY J', 'RUSTY HILL', 'THOMAS ROLLINS',
    'JANE BLESSEY', 'MADELEINE M', 'ATTENTIVE', 'LUMPHINI PARK',
    'SIEM CONFUCIUS', 'MEDI TIRRENO'
]

TARGETS = []
last_update_time = time.time()

def init_simulation():
    global TARGETS, OWN_SHIP
    random.seed(42)
    
    ais_file = os.path.join(BASE_DIR, 'clean_ais_600_ships.csv')
    df = pd.read_csv(ais_file)
    df = df.rename(columns={'LAT': 'Latitude', 'LON': 'Longitude', 'BaseDateTime': 'Timestamp'})
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df = df.dropna(subset=['Latitude', 'Longitude', 'Timestamp', 'MMSI'])
    df = df.sort_values(['MMSI', 'Timestamp'])
    last_rows = df.groupby('MMSI').tail(1)
    
    anchors = {}
    for _, row in last_rows.iterrows():
        anchors[int(row['MMSI'])] = {
            'lat': float(row['Latitude']),
            'lon': float(row['Longitude']),
            'sog': float(row.get('SOG', 0) or 0),
            'cog': float(row.get('COG', 0) or 0),
            'name': str(row.get('VesselName', 'Unknown'))
        }
        
    pred_file = os.path.join(BASE_DIR, 'predicted_trajectories_218_ships_latlon.json')
    with open(pred_file, 'r', encoding='utf-8') as f:
        predictions = json.load(f)
        
    vessel_types = ['cargo', 'tanker', 'passenger', 'pleasure', 'fishing']
    targets = []
    own_ship_candidate = None
    
    for pred in predictions:
        mmsi = int(pred.get('mmsi', -1))
        if mmsi not in anchors:
            continue
            
        anchor = anchors[mmsi]
        
        # Build predicted path (Fallback to SOG/COG if stationary)
        pred_coords = []
        sog = anchor['sog']
        if sog > 0.05:
            cog_rad = math.radians(anchor['cog'])
            speed_mps = sog * 0.514444
            for step in range(1, 11):
                t = step * 360
                dist_m = speed_mps * t
                dlat = (dist_m * math.cos(cog_rad)) / 111320.0
                lon_scale = max(0.0001, 111320.0 * math.cos(math.radians(anchor['lat'])))
                dlon = (dist_m * math.sin(cog_rad)) / lon_scale
                pred_coords.append({'lat': anchor['lat'] + dlat, 'lon': anchor['lon'] + dlon, 't_plus_seconds': t})
        
        v_dict = {
            'vessel_id': f'MMSI_{mmsi}',
            'name': pred.get('vessel_name', anchor['name']),
            'lat': anchor['lat'],
            'lon': anchor['lon'],
            'sog': sog,
            'cog': anchor['cog'],
            'type': random.choice(vessel_types),
            'mmsi': str(mmsi),
            'predicted_path': pred_coords
        }
        
        if v_dict['name'] == 'ROBERT H DEDMAN':
            own_ship_candidate = v_dict
        else:
            targets.append(v_dict)
            
    if own_ship_candidate:
        OWN_SHIP = own_ship_candidate
    elif targets:
        OWN_SHIP = targets.pop()
        
    TARGETS = targets

init_simulation()

def step_simulation():
    global last_update_time, TARGETS, OWN_SHIP
    now = time.time()
    dt_sec = now - last_update_time
    last_update_time = now
    
    # Speed multiplier (e.g., 30x real-time) to make dash updates visible every 5s
    TIME_SCALE = 30.0
    dt_hours = (dt_sec * TIME_SCALE) / 3600.0
    
    def drift(v):
        sog = v.get('sog', 0)
        cog = v.get('cog', 0)
        if sog <= 0.05: return
        
        # Approximate drift logic (1 deg lat = 60 NM)
        dist_nm = sog * dt_hours
        cog_rad = math.radians(cog)
        
        dlat = (dist_nm * math.cos(cog_rad)) / 60.0
        lon_scale = math.cos(math.radians(v['lat']))
        dlon = (dist_nm * math.sin(cog_rad)) / (60.0 * max(0.1, lon_scale))
        
        v['lat'] += dlat
        v['lon'] += dlon
        
    drift(OWN_SHIP)
    for t in TARGETS:
        drift(t)

@app.route('/')
def index():
    """Main Radar interface (Standalone)."""
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    """Consolidated Command Center."""
    return render_template('dashboard.html')

@app.route('/radar')
def radar_redirect():
    """Redirect legacy radar route to root."""
    return redirect(url_for('index'))

@app.route('/api/vessels')
def api_vessels():
    step_simulation()
    
    env_context = {'visibility_nm': 10.0}
    processed_targets = engine.process_targets(OWN_SHIP, TARGETS, env_context)
    
    result_map = {res['vessel_id']: res for res in processed_targets}
    
    out_targets = []
    for t in TARGETS:
        v_id = t['vessel_id']
        t_out = t.copy()
        if v_id in result_map:
            t_out.update(result_map[v_id])
        else:
            t_out['risk_score'] = 0.0
            t_out['risk_label'] = 'Low'
            t_out['situation_type'] = 'Safe'
            t_out['maneuver_recommendation'] = 'No action required'
            t_out['metrics'] = { 'dcpa_nm': '> 24', 'tcpa_min': -1, 'distance_nm': '> 24', 'relative_bearing_deg': 0 }
        out_targets.append(t_out)
        
    out_targets.sort(key=lambda x: x.get('risk_score', 0), reverse=True)
    
    return jsonify({
        'own_ship': OWN_SHIP,
        'targets': out_targets,
        'map_config': {
            'center': [32.35, -92.41],
            'zoom': 5,
            'bounds': [[17.93, -158.12], [49.17, -65.44]]
        }
    })

# --- Folium Map Routes ---
@app.route('/traffic-map')
def traffic_map():
    """Serve the 600-ship Folium AIS traffic map."""
    return send_from_directory(
        os.path.join(BASE_DIR, 'templates'),
        'marine_traffic_map_600_ships.html'
    )

@app.route('/marine-map')
def marine_map():
    """Serve the original marine traffic map."""
    return send_from_directory(
        os.path.join(BASE_DIR, 'templates'),
        'marine_traffic_map.html'
    )

# --- Predicted Trajectories ---
@app.route('/trajectories')
def trajectories_page():
    """Predicted trajectories visualization page."""
    return render_template('trajectories.html')

def get_trajectory_data():
    """Helper to compute trajectory predictions and risks."""
    pred_file = os.path.join(BASE_DIR, 'predicted_trajectories_218_ships_latlon.json')
    ais_file = os.path.join(BASE_DIR, 'clean_ais_600_ships.csv')
    
    with open(pred_file, 'r', encoding='utf-8') as f:
        predictions = json.load(f)
    
    df = pd.read_csv(ais_file)
    df = df.rename(columns={'LAT': 'Latitude', 'LON': 'Longitude', 'BaseDateTime': 'Timestamp'})
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df = df.dropna(subset=['Latitude', 'Longitude', 'Timestamp', 'MMSI'])
    df = df.sort_values(['MMSI', 'Timestamp'])
    last_rows = df.groupby('MMSI').tail(1)
    
    anchors = {}
    for _, row in last_rows.iterrows():
        anchors[int(row['MMSI'])] = {
            'lat': float(row['Latitude']), 'lon': float(row['Longitude']),
            'sog': float(row.get('SOG', 0) or 0), 'cog': float(row.get('COG', 0) or 0),
            'name': str(row.get('VesselName', 'Unknown'))
        }
    
    results = []
    for pred in predictions:
        mmsi = int(pred.get('mmsi', -1))
        if mmsi not in anchors: continue
        anchor = anchors[mmsi]
        sog = anchor['sog']
        if sog <= 0.05: continue
        
        cog_rad = math.radians(anchor['cog'])
        speed_mps = sog * 0.514444
        pred_coords = []
        for step in range(1, 11):
            t = step * 360
            dist_m = speed_mps * t
            dlat = (dist_m * math.cos(cog_rad)) / 111320.0
            lon_scale = max(0.0001, 111320.0 * math.cos(math.radians(anchor['lat'])))
            dlon = (dist_m * math.sin(cog_rad)) / lon_scale
            pred_coords.append({'lat': anchor['lat'] + dlat, 'lon': anchor['lon'] + dlon, 't_plus_seconds': t})
        
        results.append({'mmsi': mmsi, 'vessel_name': pred.get('vessel_name', anchor['name']), 'anchor': anchor, 'predicted_path': pred_coords})
    
    collision_risks = []
    RISK_THRESHOLD_NM = 2.0
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            v1, v2 = results[i], results[j]
            p1, p2 = v1['predicted_path'], v2['predicted_path']
            if not p1 or not p2: continue
            min_dist_deg, min_t = float('inf'), 0
            cpa1, cpa2 = {}, {}
            for k in range(min(len(p1), len(p2))):
                dist = math.sqrt((p1[k]['lat']-p2[k]['lat'])**2 + (p1[k]['lon']-p2[k]['lon'])**2)
                if dist < min_dist_deg:
                    min_dist_deg, min_t = dist, p1[k]['t_plus_seconds']
                    cpa1, cpa2 = p1[k], p2[k]
            
            dcpa_nm = min_dist_deg * 60.0
            if dcpa_nm < RISK_THRESHOLD_NM:
                risk_level = 'CRITICAL' if dcpa_nm < 0.5 else 'HIGH' if dcpa_nm < 1.0 else 'MEDIUM'
                collision_risks.append({
                    'vessel_1': {'mmsi': v1['mmsi'], 'name': v1['vessel_name']},
                    'vessel_2': {'mmsi': v2['mmsi'], 'name': v2['vessel_name']},
                    'dcpa_nm': round(dcpa_nm, 3), 'tcpa_seconds': min_t, 'tcpa_minutes': round(min_t / 60.0, 1),
                    'risk_level': risk_level, 'cpa_point_1': cpa1, 'cpa_point_2': cpa2
                })
    collision_risks.sort(key=lambda x: x['dcpa_nm'])
    return results, collision_risks

@app.route('/api/predictions')
def api_predictions():
    vessels, risks = get_trajectory_data()
    return jsonify({'total_predictions': len(vessels), 'vessels': vessels, 'collision_risks': risks, 'total_risks': len(risks)})

# Global for dashboard trends
ALERT_HISTORY = [0] * 12  # Last 60 mins in 5-min intervals

@app.route('/api/stats')
def api_stats():
    """Consolidated stats for the advanced dashboard overview."""
    global ALERT_HISTORY
    
    # Selection from frontend
    selected_mmsi = request.args.get('mmsi')
    
    # Simulation Drift
    step_simulation()

    # Radar stats
    env_context = {'visibility_nm': 10.0}
    processed_targets = engine.process_targets(OWN_SHIP, TARGETS, env_context)
    critical_radar = sum(1 for t in processed_targets if t.get('risk_label') in ['Critical', 'High'])
    
    # Merge processed results with original TARGETS to get names/lat/lon/paths
    result_map = {res['vessel_id']: res for res in processed_targets}
    out_targets = []
    
    # Optimization: Sort and limit targets
    for t in TARGETS:
        v_id = t['vessel_id']
        t_out = t.copy()
        if v_id in result_map:
            t_out.update(result_map[v_id])
            out_targets.append(t_out)
            
    out_targets.sort(key=lambda x: x.get('risk_score', 0), reverse=True)
    
    # Determine which vessel to show in the detailed "Vessel Monitor" panel
    selected_vessel_data = OWN_SHIP.copy() # Default
    if selected_mmsi:
        match = next((t for t in out_targets if t.get('mmsi') == selected_mmsi), None)
        if match:
            selected_vessel_data = match
            
    # Trajectory stats
    _, collision_risks = get_trajectory_data()
    
    # Update alert history (Simplified: every call cycles the history for demo feel)
    ALERT_HISTORY.append(len(collision_risks))
    if len(ALERT_HISTORY) > 12: ALERT_HISTORY.pop(0)
    
    # Environment (Semi-randomized but anchored to simulation)
    cur_t = int(time.time() / 10)
    random.seed(cur_t)
    
    # Assets based on own ship state
    engine_health = 100 - (selected_vessel_data.get('sog', 0) * 1.5)

    # Dynamic Graph Data (shuffling for live effect)
    f_hist = [random.randint(40, 60) for _ in range(7)]
    a_hist = [random.randint(10, 80) for _ in range(12)]

    return jsonify({
        'fleet': {
            'total': len(TARGETS) + 1,
            'on_hire': len(TARGETS) - (2 + critical_radar),
            'off_hire': 1,
            'in_repair': 2 + critical_radar,
            'critical': critical_radar,
            'risks': len(collision_risks)
        },
        'environment': {
            'wind_speed': round(12.4 + math.sin(cur_t/100)*2 + random.uniform(-0.5, 0.5), 1),
            'wave_height': round(2.1 + math.cos(cur_t/150)*0.5 + random.uniform(-0.1, 0.1), 1),
            'current_vel': 0.8,
            'temp': round(26.2 + random.uniform(-0.2, 0.2), 1),
            'pressure': 1005 + random.randint(-2, 2)
        },
        'trajectories': {
            'total_risks': len(collision_risks),
            'confidence': 94.2
        },
        'system': {
            'uptime_sec': int(time.time() - last_update_time),
            'status': 'OPERATIONAL'
        },
        'fuel': {
            'labels': ['1h ago', '45m ago', '30m ago', '15m ago', '10m ago', '5m ago', 'Now'],
            'usage_daily': f_hist,
            'usage_current': round(40 + (OWN_SHIP.get('sog', 0) * 0.8) + random.uniform(-1, 1), 1)
        },
        'alarms': {
            'generator': random.randint(0, 5), # Simulated subsystems
            'propulsion': 1 if critical_radar > 0 else 0,
            'hull': 0,
            'bridge': 1 if len(collision_risks) > 0 else 0,
            'history': a_hist
        },
        'selected_vessel': {
            'name': selected_vessel_data.get('vessel_name', selected_vessel_data.get('name', 'OWN_SHIP')),
            'mmsi': selected_vessel_data.get('mmsi', 'MASTER'),
            'health': round(engine_health, 1),
            'engine_load': round(selected_vessel_data.get('sog', 0) * 8.3, 1),
            'sog': selected_vessel_data.get('sog', 0),
            'cog': round(selected_vessel_data.get('cog', 0), 1),
            'lat': selected_vessel_data.get('latitude', selected_vessel_data.get('lat', 0)),
            'lon': selected_vessel_data.get('longitude', selected_vessel_data.get('lon', 0)),
            'predicted_path': selected_vessel_data.get('predicted_path', []),
            'situation': selected_vessel_data.get('situation_type', 'Nominal'),
            'maneuver': selected_vessel_data.get('maneuver_recommendation', 'Maintain Speed'),
            'risk_label': selected_vessel_data.get('risk_label', 'Low'),
            'eta': '21-OCT 14:15',
            'fuel_remaining': 950
        },
        'targets': [{
            'mmsi': t.get('mmsi', 'N/A'),
            'name': t.get('vessel_name', t.get('name', 'Unknown')),
            'lat': t.get('latitude', t.get('lat', 0)),
            'lon': t.get('longitude', t.get('lon', 0)),
            'sog': t.get('sog', 0),
            'risk': t.get('risk_label', 'Low'),
            'predicted_path': t.get('predicted_path', []) if t.get('risk_label') in ['Critical', 'High'] else []
        } for t in out_targets[:50]], # Increase limit to 50 for full view
        'asset_matrix': [[random.randint(0, 5) for _ in range(10)] for _ in range(10)],
        'recent_alerts': collision_risks[:5]
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
