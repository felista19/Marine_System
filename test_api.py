import urllib.request, json

r = urllib.request.urlopen('http://127.0.0.1:5000/api/predictions')
d = json.loads(r.read())

print(f"Vessels with predictions: {d['total_predictions']}")
print(f"Collision risks found: {d['total_risks']}")
print()

for risk in d['collision_risks'][:10]:
    print(f"  [{risk['risk_level']}] {risk['vessel_1']['name']} <-> {risk['vessel_2']['name']}")
    print(f"    DCPA: {risk['dcpa_nm']:.3f} NM | TCPA: {risk['tcpa_minutes']}m")
    print()
