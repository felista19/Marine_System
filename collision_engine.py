import numpy as np
import math
import collections
import json

class CollisionEngine:
    """
    A robust Risk Assessment Engine for ARPA/AIS-integrated collision avoidance.
    Processes AIS data streams, calculates kinetics (CPA, TCPA), 
    and classifies encounters based on COLREGs.
    """
    def __init__(self, safety_threshold_nm=0.5, history_len=5):
        self.safety_threshold_nm = safety_threshold_nm
        self.history_len = history_len
        # Internal state memory for hysteresis smoothing.
        # target_history[vessel_id] = {'sog': deque(), 'cog': deque()}
        self.target_history = collections.defaultdict(
            lambda: {'sog': collections.deque(maxlen=history_len), 
                     'cog': collections.deque(maxlen=history_len)}
        )

    def _normalize_angle(self, angle):
        """Normalize angle to 0.0 - 359.9 degrees."""
        return angle % 360.0

    def _angle_diff(self, a, b):
        """Calculate the shortest difference between two angles (-180 to 180)"""
        diff = self._normalize_angle(a - b)
        if diff > 180:
            diff -= 360
        return diff

    def _smooth_data(self, target):
        """Apply hysteresis smoothing using moving average on SOG and COG."""
        v_id = target.get('vessel_id')
        if not v_id:
            return target.get('sog', 0.0), target.get('cog', 0.0)

        history = self.target_history[v_id]
        history['sog'].append(target.get('sog', 0.0))
        history['cog'].append(target.get('cog', 0.0))
        
        sog_history = list(history['sog'])
        cog_history = list(history['cog'])
        
        avg_sog = sum(sog_history) / len(sog_history)
        
        # We need a special way to average angles (COG) using vectors
        # Using list snapshots to avoid RuntimeError: deque mutated during iteration
        sin_sum = sum(math.sin(math.radians(c)) for c in cog_history)
        cos_sum = sum(math.cos(math.radians(c)) for c in cog_history)
        avg_cog = self._normalize_angle(math.degrees(math.atan2(sin_sum, cos_sum)))
        
        return avg_sog, avg_cog

    def _calculate_kinematics(self, os_state, tv_state):
        """Calculate DCPA, TCPA, True Bearing, Relative Bearing, and Distances."""
        # Convert Lat/Lon to cartesian (1 min lat = 1 NM approx limit to < 24NM local accuracy)
        os_lat_rad = math.radians(os_state['lat'])
        
        # dx is in NM (East-West axis)
        dx = (tv_state['lon'] - os_state['lon']) * math.cos(os_lat_rad) * 60.0
        # dy is in NM (North-South axis)
        dy = (tv_state['lat'] - os_state['lat']) * 60.0
        
        distance_nm = math.hypot(dx, dy)
        
        # True Bearing from OS to TV
        # In atan2(X, Y), True North is Y (0 deg returned), East is X (90 deg returned).
        true_bearing = self._normalize_angle(math.degrees(math.atan2(dx, dy)))
        relative_bearing = self._normalize_angle(true_bearing - os_state['cog'])

        # Velocity vectors (North = Y-axis, East = X-axis) in knots
        v_os_x = os_state['sog'] * math.sin(math.radians(os_state['cog']))
        v_os_y = os_state['sog'] * math.cos(math.radians(os_state['cog']))
        
        v_tv_x = tv_state['sog'] * math.sin(math.radians(tv_state['cog']))
        v_tv_y = tv_state['sog'] * math.cos(math.radians(tv_state['cog']))
        
        # Relative velocity vector
        v_rel_x = v_tv_x - v_os_x
        v_rel_y = v_tv_y - v_os_y
        v_rel_sq = v_rel_x**2 + v_rel_y**2
        
        if v_rel_sq < 1e-6:
            # Same speed and course
            tcpa = 0.0
            dcpa = distance_nm
        else:
            # Output in hours
            tcpa = -(dx * v_rel_x + dy * v_rel_y) / v_rel_sq
            x_cpa = dx + v_rel_x * tcpa
            y_cpa = dy + v_rel_y * tcpa
            dcpa = math.hypot(x_cpa, y_cpa)
            
        return {
            'distance_nm': distance_nm,
            'true_bearing': true_bearing,
            'relative_bearing': relative_bearing,
            'dcpa': dcpa,
            'tcpa': tcpa
        }

    def _classify_colregs(self, relative_bearing, os_cog, tv_cog):
        """Classify the encounter based on COLREGs logic."""
        # Head-on: TV relative bearing is +/- 10 degrees from bow, and courses are reciprocal
        rb_diff = self._angle_diff(relative_bearing, 0)
        course_diff = math.fabs(self._angle_diff(tv_cog, os_cog + 180.0))
        
        if math.fabs(rb_diff) <= 10.0 and course_diff <= 15.0:
            return "Head-On", "Alter course to Starboard"
            
        # Overtaking: tv relative bearing is abaft the beam (112.5 to 247.5 degrees)
        # Situation: Target is catching up from behind.
        if 112.5 <= relative_bearing <= 247.5:
            return "Overtaking - OS is Stand-On", "Maintain course and speed"
            
        # Crossing situations
        if 0.0 < relative_bearing < 112.5:
            # Starboard side - Own Ship gives way
            return "Crossing - OS is Give-Way", "Alter course to Starboard / Reduce speed"
        elif 247.5 < relative_bearing < 360.0:
            # Port side - Own ship stands on
            return "Crossing - OS is Stand-On", "Maintain course and speed"
            
        return "Unknown Situation", "Monitor carefully"

    def _calculate_risk_score(self, kinematics, target, env_context):
        """Calculates a Multi-factor risk score bound between 0.0 and 1.0"""
        dcpa = kinematics['dcpa']
        tcpa = kinematics['tcpa']
        distance = kinematics['distance_nm']
        
        # If passed or moving away or far distance, very low risk
        if tcpa < -0.1 or distance > 24.0:
            return 0.0
            
        # CPA Urgency (Exponential decay)
        # 1.0 at DCPA=0, decays to ~0.5 at self.safety_threshold_nm
        k_cpa = math.log(2) 
        cpa_risk = math.exp(-k_cpa * (dcpa / self.safety_threshold_nm))
        
        # Time Sensitivity 
        # Tuning: 1 hour TCPA = ~0.1 time_risk multiplier
        k_time = 2.3  
        time_risk = math.exp(-k_time * max(0, tcpa)) if tcpa >= 0 else 0.0
        
        # Base factor heavily prioritizes closest proximity scaling bounds
        base_risk = (cpa_risk * 0.7) + (time_risk * 0.3)
        
        # Vessel Size/Type weight
        vessel_type = target.get('type', 'unknown').lower()
        type_weight = 1.0
        if vessel_type in ['tanker', 'cargo', 'passenger']:
            type_weight = 1.2
        elif vessel_type in ['pleasure', 'sailing']:
            type_weight = 0.8
            
        # Environmental Context
        visibility = env_context.get('visibility_nm', 10.0)
        env_multiplier = 1.0
        if visibility < 2.0:
            env_multiplier = 1.3 # High risk context
            
        final_risk = base_risk * type_weight * env_multiplier
        return min(1.0, max(0.0, final_risk))

    def _get_risk_label(self, score):
        if score > 0.8: return "Critical"
        if score >= 0.5: return "High"
        if score >= 0.2: return "Medium"
        return "Low"

    def process_targets(self, own_ship, targets, env_context):
        """
        Processes a stream of AIS targets relative to Own Ship.
        Applies noise filters, computes kinetics, evaluates COLREGs risk.
        Returns a sorted JSON-ready list.
        """
        results = []
        
        for tgt in targets:
            # Hysteresis smoothing
            v_id = tgt.get('vessel_id', 'unknown')
            sog, cog = self._smooth_data(tgt)
            
            tgt_smooth = tgt.copy()
            tgt_smooth['sog'] = sog
            tgt_smooth['cog'] = cog
            
            kin = self._calculate_kinematics(own_ship, tgt_smooth)
            
            # === FILTERING LOOP ===
            # Range culling filter (Target > 24 NM)
            if kin['distance_nm'] > 24.0:
                continue
                
            # Static target noise filter (SOG < 0.5) UNLESS DCPA is dangerous
            if tgt_smooth['sog'] < 0.5 and kin['dcpa'] > self.safety_threshold_nm:
                continue
                
            # Bearing Sector Filtering (Forward 180 degrees)
            # Retain targets forward of the beam (RB <= 90 or RB >= 270) 
            # Or targets with dangerous DCPA (Overtaking)
            in_forward_arc = (kin['relative_bearing'] <= 90.0 or kin['relative_bearing'] >= 270.0)
            if not in_forward_arc and kin['dcpa'] > self.safety_threshold_nm:
                continue
                
            # Scoring & Classification
            risk_score = self._calculate_risk_score(kin, tgt_smooth, env_context)
            risk_label = self._get_risk_label(risk_score)
            
            situation, maneuver = self._classify_colregs(
                kin['relative_bearing'], own_ship['cog'], tgt_smooth['cog']
            )
            
            # Format outputs
            results.append({
                'vessel_id': v_id,
                'risk_score': round(risk_score, 4),
                'risk_label': risk_label,
                'situation_type': situation,
                'maneuver_recommendation': maneuver,
                'metrics': {
                    'dcpa_nm': round(kin['dcpa'], 3),
                    'tcpa_min': round(kin['tcpa'] * 60.0, 1),
                    'distance_nm': round(kin['distance_nm'], 2),
                    'relative_bearing_deg': round(kin['relative_bearing'], 1)
                }
            })
            
        # Highest risk first
        results.sort(key=lambda x: x['risk_score'], reverse=True)
        return results


# == Verification Module Block ==
if __name__ == "__main__":
    engine = CollisionEngine(safety_threshold_nm=0.5, history_len=3)
    
    os_state = {
        'lat': 40.0,
        'lon': -73.0,
        'sog': 15.0, # knots
        'cog': 0.0   # heading North
    }
    
    # Simulating 4 vessels with specific scenarios
    targets = [
        # Target 1: Head-On, Tanker
        {
            'vessel_id': 'V1-HEADON',
            'lat': 40.1,    # Exactly 6 NM North
            'lon': -73.0,   
            'sog': 12.0,
            'cog': 180.0,   # Reciprocal course
            'type': 'tanker'
        },
        # Target 2: Crossing Starboard Bow -> OS Give-Way
        {
            'vessel_id': 'V2-STBD',
            'lat': 40.05,   # ~3 NM North
            'lon': -72.95,  # ~2.3 NM East
            'sog': 20.0,
            'cog': 270.0,   # Heading West (crossing our path)
            'type': 'cargo'
        },
        # Target 3: Distant Filtering test -> Should not appear
        {
            'vessel_id': 'V3-FAR',
            'lat': 40.5,    # 30 NM away
            'lon': -73.0,
            'sog': 10.0,
            'cog': 180.0,
            'type': 'pleasure'
        },
        # Target 4: Anchored Target -> Should not appear (SOG 0.1, not collision course)
        {
            'vessel_id': 'V4-ANCHOR',
            'lat': 40.0,
            'lon': -72.9,
            'sog': 0.1,
            'cog': 0.0,
            'type': 'fishing'
        }
    ]
    
    env_context = {'visibility_nm': 5.0} # Good visibility
    
    print("\\n--- Collision Risk Engine Simulator ---")
    results = engine.process_targets(os_state, targets, env_context)
    print(json.dumps(results, indent=2))
