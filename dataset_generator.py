import numpy as np
import pandas as pd
import os
from collision_engine import CollisionEngine

def generate_synthetic_dataset(n_samples=50000, output_path='data/ship_encounters.csv'):
    np.random.seed(42)

    print("Generating base trajectories...")
    x1 = np.random.uniform(-0.5, 0.5, n_samples)
    y1 = np.random.uniform(-0.5, 0.5, n_samples)
    v1 = np.random.uniform(5, 25, n_samples)
    theta1_deg = np.random.uniform(0, 360, n_samples)
    theta1 = np.radians(theta1_deg)
    vx1 = v1 * np.sin(theta1)
    vy1 = v1 * np.cos(theta1)

    r = np.random.uniform(1, 10, n_samples)
    angle_deg = np.random.uniform(0, 360, n_samples)
    angle = np.radians(angle_deg)
    x2 = x1 + r * np.sin(angle)
    y2 = y1 + r * np.cos(angle)
    v2 = np.random.uniform(5, 25, n_samples)
    theta2_deg = np.random.uniform(0, 360, n_samples)
    theta2 = np.radians(theta2_deg)
    vx2 = v2 * np.sin(theta2)
    vy2 = v2 * np.cos(theta2)

    # Collision Course Injection (~20% of data)
    collision_indices = np.random.choice(n_samples, size=int(n_samples * 0.2), replace=False)
    for idx in collision_indices:
        time_to_col = np.random.uniform(10/60, 30/60) 
        col_x = x1[idx] + vx1[idx] * time_to_col
        col_y = y1[idx] + vy1[idx] * time_to_col
        
        v2[idx] = np.random.uniform(10, 25)
        b_start_distance = v2[idx] * time_to_col
        b_start_angle = np.random.uniform(0, 2*np.pi)
        
        x2[idx] = col_x - b_start_distance * np.sin(b_start_angle)
        y2[idx] = col_y - b_start_distance * np.cos(b_start_angle)
        
        theta2[idx] = b_start_angle
        theta2_deg[idx] = np.degrees(theta2[idx])
        vx2[idx] = v2[idx] * np.sin(theta2[idx])
        vy2[idx] = v2[idx] * np.cos(theta2[idx])

    print("Evaluating targets through CollisionEngine...")
    engine = CollisionEngine(safety_threshold_nm=0.5)
    env_context = {'visibility_nm': 10.0}
    
    dcpa_array = np.zeros(n_samples)
    tcpa_array = np.zeros(n_samples)
    risk_array = np.zeros(n_samples, dtype=int)
    risk_score_array = np.zeros(n_samples)
    
    for i in range(n_samples):
        if i % 10000 == 0 and i > 0:
            print(f"Processed {i}/{n_samples} encounters...")
            
        # Map X,Y (NM) to pseudo-coords near Equator (1 min Lat = 1 NM, 1 min Lon = 1 NM)
        os_state = {
            'lat': y1[i] / 60.0,
            'lon': x1[i] / 60.0,
            'sog': v1[i],
            'cog': theta1_deg[i]
        }
        
        tv_state = {
            'vessel_id': f'TGT_{i}',
            'lat': y2[i] / 60.0,
            'lon': x2[i] / 60.0,
            'sog': v2[i],
            'cog': theta2_deg[i],
            'type': 'cargo'
        }
        
        # We ensure it's evaluated freshly without memory by initializing a fresh engine array each iteration? 
        # Actually `history` stores past frames, but here we only have 1 frame. The engine will gracefully take the single frame.
        
        results = engine.process_targets(os_state, [tv_state], env_context)
        
        if len(results) > 0:
            res = results[0]
            dcpa_array[i] = res['metrics']['dcpa_nm']
            tcpa_array[i] = res['metrics']['tcpa_min'] / 60.0 
            risk_score_array[i] = res['risk_score']
            
            # Label as 1 if High or Critical risk
            if res['risk_label'] in ["High", "Critical"]:
                risk_array[i] = 1
        else:
            # If Engine filtered it out completely
            dcpa_array[i] = np.nan
            tcpa_array[i] = np.nan
            risk_score_array[i] = 0.0
            risk_array[i] = 0

    print("Constructing DataFrame...")
    data = pd.DataFrame({
        'Ship_A_X': x1, 'Ship_A_Y': y1, 'Ship_A_SOG': v1, 'Ship_A_COG': theta1_deg,
        'Ship_B_X': x2, 'Ship_B_Y': y2, 'Ship_B_SOG': v2, 'Ship_B_COG': theta2_deg,
        'DCPA': dcpa_array, 'TCPA': tcpa_array, 'Risk_Score': risk_score_array,
        'Risk': risk_array
    })
    
    # Drop rows that were bypassed/filtered
    data = data.dropna()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    data.to_csv(output_path, index=False)
    print(f"Generated {len(data)} valid samples. Risk instances: {np.sum(data['Risk'])} ({np.mean(data['Risk'])*100:.2f}%)")
    print(f"Saved dataset to {output_path}")

if __name__ == "__main__":
    generate_synthetic_dataset()
