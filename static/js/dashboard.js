// Tile layers
const TILES = {
    dark: 'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
    light: 'https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png',
    satellite: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
};

// Globals
let map;
let ownShipMarker;
let targetMarkers = {};
let riskPolylines = [];
let cogLines = [];
let chartInstance;
let selectedVesselId = null;
let activeFilter = 'all';
let firstLoad = true;

// Initialize Map with multiple layers
function initMap() {
    const darkLayer = L.tileLayer(TILES.dark, { maxZoom: 18, attribution: '&copy; CARTO' });
    const lightLayer = L.tileLayer(TILES.light, { maxZoom: 18, attribution: '&copy; CARTO' });
    const satLayer = L.tileLayer(TILES.satellite, { maxZoom: 18, attribution: '&copy; Esri' });

    map = L.map('map', {
        zoomControl: false,
        attributionControl: false,
        layers: [darkLayer],
        preferCanvas: true
    }).setView([29.35, -94.78], 8);

    // Layer control
    const baseMaps = {
        "🌑 Dark Navigation": darkLayer,
        "☀️ Light Chart": lightLayer,
        "🛰️ Satellite": satLayer
    };
    L.control.layers(baseMaps, null, { position: 'topright', collapsed: true }).addTo(map);

    // Zoom control at bottom right
    L.control.zoom({ position: 'bottomright' }).addTo(map);

    // MiniMap
    const miniTile = L.tileLayer(TILES.dark, { maxZoom: 18 });
    const miniMap = new L.Control.MiniMap(miniTile, {
        toggleDisplay: true,
        minimized: false,
        position: 'bottomright',
        width: 140,
        height: 100
    });
    miniMap.addTo(map);
}

function initChart() {
    const ctx = document.getElementById('riskChart').getContext('2d');
    chartInstance = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Safe', 'Medium', 'High/Critical'],
            datasets: [{
                data: [0, 0, 0],
                backgroundColor: ['#00ff88', '#ff9d00', '#ff003c'],
                borderWidth: 0,
                hoverOffset: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '72%',
            plugins: {
                legend: {
                    display: true,
                    position: 'bottom',
                    labels: {
                        color: '#94a3b8',
                        font: { size: 10, family: 'Inter' },
                        padding: 10,
                        boxWidth: 12,
                        boxHeight: 12
                    }
                }
            }
        }
    });
}

function getShipIconSvg(color, heading) {
    return `
        <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24"
             style="transform: rotate(${heading}deg); filter: drop-shadow(0 0 4px ${color}80);">
            <path d="M12 2L4 20L12 16L20 20L12 2Z" fill="${color}" stroke="${color}" stroke-width="1.5" stroke-linejoin="round"/>
        </svg>
    `;
}

function getOwnShipSvg(heading) {
    return `
        <svg xmlns="http://www.w3.org/2000/svg" width="30" height="30" viewBox="0 0 30 30"
             style="transform: rotate(${heading}deg); filter: drop-shadow(0 0 8px #00f3ff);">
            <path d="M15 2L5 26L15 21L25 26L15 2Z" fill="#00f3ff" stroke="#00f3ff" stroke-width="2" stroke-linejoin="round"/>
            <circle cx="15" cy="15" r="3" fill="#070B19" stroke="#00f3ff" stroke-width="1"/>
        </svg>
    `;
}

function getColorForRisk(label) {
    if (label === 'Critical' || label === 'High') return '#ff003c';
    if (label === 'Medium') return '#ff9d00';
    return '#00ff88';
}

// Fetch Data Cycle
async function fetchVessels() {
    try {
        const res = await fetch('/api/predictions');
        const rootData = await res.json();
        
        const vessels = rootData.vessels || [];
        const risks = rootData.collision_risks || [];
        
        let own_ship_raw = vessels.find(v => v.vessel_name === 'ROBERT H DEDMAN') || vessels[0];
        if (!own_ship_raw) return;
        
        const own_ship = {
            mmsi: own_ship_raw.mmsi,
            lat: own_ship_raw.anchor.lat,
            lon: own_ship_raw.anchor.lon,
            sog: own_ship_raw.anchor.sog,
            cog: own_ship_raw.anchor.cog,
            predicted_path: own_ship_raw.predicted_path
        };
        
        // Build risk map mapping MMSI to strongest risk
        const riskMap = {}; // mmsi -> { level: number, label: string, risk: object }
        const threatLines = []; // { lat1, lon1, lat2, lon2, color }
        
        const mmsiToPos = {};
        vessels.forEach(v => { mmsiToPos[v.mmsi] = [v.anchor.lat, v.anchor.lon]; });
        
        risks.forEach(r => {
            const level = r.risk_level === 'CRITICAL' ? 3 : (r.risk_level === 'HIGH' ? 2 : 1);
            const label = r.risk_level === 'CRITICAL' ? 'Critical' : (r.risk_level === 'HIGH' ? 'High' : 'Medium');
            
            [r.vessel_1.mmsi, r.vessel_2.mmsi].forEach(mmsi => {
                const m = Number(mmsi);
                if (!riskMap[m] || riskMap[m].level < level) {
                    riskMap[m] = { level, label, risk: r };
                }
            });
            
            // Collect threat lines between colliding peers
            const p1 = mmsiToPos[Number(r.vessel_1.mmsi)];
            const p2 = mmsiToPos[Number(r.vessel_2.mmsi)];
            if (p1 && p2) {
                threatLines.push({
                    lat1: p1[0], lon1: p1[1],
                    lat2: p2[0], lon2: p2[1],
                    color: level === 3 ? '#ff003c' : (level === 2 ? '#ff003c' : '#ff9d00')
                });
            }
        });
        
        const targets = vessels.filter(v => v.mmsi !== own_ship.mmsi).map(v => {
            const m = Number(v.mmsi);
            const rData = riskMap[m];
            return {
                vessel_id: `MMSI_${v.mmsi}`,
                mmsi: String(v.mmsi),
                name: v.vessel_name,
                lat: v.anchor.lat,
                lon: v.anchor.lon,
                sog: v.anchor.sog,
                cog: v.anchor.cog,
                type: 'unknown',
                predicted_path: v.predicted_path,
                risk_label: rData ? rData.label : 'Low',
                metrics: {
                    dcpa_nm: rData ? rData.risk.dcpa_nm.toFixed(2) : '--',
                    tcpa_min: rData ? rData.risk.tcpa_minutes : -1,
                    distance_nm: '--',
                    relative_bearing_deg: '--'
                },
                situation_type: rData ? rData.label + ' Risk detected.' : 'Safe',
                maneuver_recommendation: rData ? 'Adjust course or speed immediately.' : 'No action required'
            };
        });

        // Ensure targets with highest risk appear first
        targets.sort((a,b) => {
            const rA = a.risk_label === 'Critical' ? 3 : (a.risk_label === 'High' ? 2 : (a.risk_label === 'Medium' ? 1 : 0));
            const rB = b.risk_label === 'Critical' ? 3 : (b.risk_label === 'High' ? 2 : (b.risk_label === 'Medium' ? 1 : 0));
            if (rB !== rA) return rB - rA;
            if (a.metrics.dcpa_nm !== '--' && b.metrics.dcpa_nm !== '--') return parseFloat(a.metrics.dcpa_nm) - parseFloat(b.metrics.dcpa_nm);
            return Number(a.mmsi) - Number(b.mmsi);
        });

        updateDashboard({ own_ship, targets, threatLines });
    } catch(err) {
        console.error("Poll Error:", err);
    }
    setTimeout(fetchVessels, 3000);
}

function updateDashboard(data) {
    const { own_ship, targets, threatLines } = data;
    
    // 1. Own Ship Marker
    const osIcon = L.divIcon({
        html: getOwnShipSvg(own_ship.cog),
        className: 'ship-icon own-ship',
        iconSize: [30,30], iconAnchor: [15,15]
    });

    if (!ownShipMarker) {
        ownShipMarker = L.marker([own_ship.lat, own_ship.lon], {icon: osIcon, zIndexOffset: 1000}).addTo(map);
        ownShipMarker.bindTooltip(`<b>OWN SHIP</b><br>SOG: ${own_ship.sog.toFixed(1)} kn | COG: ${Math.round(own_ship.cog)}°`, {direction: 'top', offset: [0,-12]});
    } else {
        ownShipMarker.setLatLng([own_ship.lat, own_ship.lon]);
        ownShipMarker.setIcon(osIcon);
        ownShipMarker.setTooltipContent(`<b>OWN SHIP</b><br>SOG: ${own_ship.sog.toFixed(1)} kn | COG: ${Math.round(own_ship.cog)}°`);
    }

    // Fit bounds on first load
    if (firstLoad) {
        map.setView([own_ship.lat, own_ship.lon], 9);
        firstLoad = false;
    }

    // Clear old lines
    riskPolylines.forEach(l => map.removeLayer(l));
    riskPolylines = [];
    cogLines.forEach(l => map.removeLayer(l));
    cogLines = [];

    let safeCount = 0, medCount = 0, critCount = 0;
    const currentMMSIs = new Set();
    const listHtml = [];

    if (own_ship.predicted_path && own_ship.predicted_path.length > 0) {
        const coords = [[own_ship.lat, own_ship.lon], ...own_ship.predicted_path.map(p => [p.lat, p.lon])];
        const osCogLine = L.polyline(coords, {
            color: '#00f3ff', weight: 2.5, opacity: 0.65, dashArray: '6, 8'
        }).addTo(map);
        cogLines.push(osCogLine);
    } else {
        const osCogLen = own_ship.sog * 0.002; // proportional to speed
        const osEndLat = own_ship.lat + osCogLen * Math.cos(own_ship.cog * Math.PI / 180);
        const osEndLon = own_ship.lon + osCogLen * Math.sin(own_ship.cog * Math.PI / 180) / Math.cos(own_ship.lat * Math.PI / 180);
        const osCogLine = L.polyline([[own_ship.lat, own_ship.lon], [osEndLat, osEndLon]], {
            color: '#00f3ff', weight: 1.5, opacity: 0.4, dashArray: '4, 6'
        }).addTo(map);
        cogLines.push(osCogLine);
    }

    targets.forEach(t => {
        currentMMSIs.add(t.vessel_id);
        const riskLabel = t.risk_label || 'Low';
        const color = getColorForRisk(riskLabel);
        
        if (riskLabel === 'Critical' || riskLabel === 'High') critCount++;
        else if (riskLabel === 'Medium') medCount++;
        else safeCount++;

        // Map Marker
        const icon = L.divIcon({
            html: getShipIconSvg(color, t.cog),
            className: `ship-icon ${riskLabel}`,
            iconSize: [22,22], iconAnchor: [11,11]
        });
        
        if (!targetMarkers[t.vessel_id]) {
            targetMarkers[t.vessel_id] = L.marker([t.lat, t.lon], {icon}).addTo(map)
                .on('click', () => selectVessel(t.vessel_id));
        } else {
            targetMarkers[t.vessel_id].setLatLng([t.lat, t.lon]);
            targetMarkers[t.vessel_id].setIcon(icon);
        }

        // Tooltip
        const dcpaStr = t.metrics && t.metrics.dcpa_nm !== undefined ? t.metrics.dcpa_nm : '--';
        targetMarkers[t.vessel_id].setTooltipContent(
            `<b>${t.name}</b><br>MMSI: ${(t.mmsi || t.vessel_id).replace('MMSI_','')}<br>SOG: ${t.sog.toFixed(1)} kn | DCPA: ${dcpaStr} NM`
        );
        if (!targetMarkers[t.vessel_id].getTooltip()) {
            targetMarkers[t.vessel_id].bindTooltip('', {direction: 'top', offset: [0,-10]});
        }

        // Draw predicted trajectory path, or fallback to straight COG line
        if (t.predicted_path && t.predicted_path.length > 0) {
            const coords = [[t.lat, t.lon], ...t.predicted_path.map(p => [p.lat, p.lon])];
            const cl = L.polyline(coords, {
                color: color, weight: 1.5, opacity: 0.6, dashArray: '4, 6'
            }).addTo(map);
            cogLines.push(cl);
        } else {
            const cogLen = t.sog * 0.0015;
            const endLat = t.lat + cogLen * Math.cos(t.cog * Math.PI / 180);
            const endLon = t.lon + cogLen * Math.sin(t.cog * Math.PI / 180) / Math.cos(t.lat * Math.PI / 180);
            const cl = L.polyline([[t.lat, t.lon], [endLat, endLon]], {
                color: color, weight: 1, opacity: 0.35, dashArray: '3, 5'
            }).addTo(map);
            cogLines.push(cl);
        }
        
        // Threat lines are drawn globally after the target loop now.
        
        // Filter check
        const matchesFilter = (activeFilter === 'all' || riskLabel === activeFilter);

        // Build List Item
        const isActive = (selectedVesselId === t.vessel_id) ? 'active' : '';
        const displayStr = matchesFilter ? 'flex' : 'none';
        listHtml.push(`
            <div class="vessel-card search-target ${isActive}" onclick="selectVessel('${t.vessel_id}')" 
                 id="card-${t.vessel_id}" data-risk="${riskLabel}" style="display:${displayStr};">
                <div class="v-header">
                    <span class="v-name">${t.name}</span>
                    <span class="risk-${riskLabel}" style="font-size:0.72rem; font-weight:800;">${riskLabel.toUpperCase()}</span>
                </div>
                <div class="v-mmsi">MMSI: ${(t.mmsi || t.vessel_id).replace('MMSI_','')}</div>
                <div class="v-metrics">
                    <span><i class="fa-solid fa-gauge-high"></i> ${t.sog.toFixed(1)} kn</span>
                    <span><i class="fa-solid fa-ruler"></i> ${dcpaStr} NM</span>
                    <span><i class="fa-solid fa-compass"></i> ${Math.round(t.cog)}°</span>
                </div>
            </div>
        `);
        
        if (selectedVesselId === t.vessel_id) {
            updateIntelPanel(t);
        }
    });

    // Draw Peer-to-Peer Threat Lines
    if (threatLines) {
        threatLines.forEach(tl => {
            const line = L.polyline([[tl.lat1, tl.lon1], [tl.lat2, tl.lon2]], {
                color: tl.color, weight: 1.5, dashArray: '6, 8', opacity: 0.5
            }).addTo(map);
            riskPolylines.push(line);
        });
    }

    // Cleanup
    Object.keys(targetMarkers).forEach(id => {
        if (!currentMMSIs.has(id)) {
            map.removeLayer(targetMarkers[id]);
            delete targetMarkers[id];
        }
    });

    document.getElementById('vesselList').innerHTML = listHtml.join('');
    document.getElementById('tot-targets').innerText = targets.length;
    document.getElementById('crit-threats').innerText = critCount;
    document.getElementById('med-threats').innerText = medCount;
    
    chartInstance.data.datasets[0].data = [safeCount, medCount, critCount];
    chartInstance.update();
    
    window.latestTargets = targets;
}

function selectVessel(id) {
    selectedVesselId = id;
    const v = window.latestTargets.find(x => x.vessel_id === id);
    if (v) {
        updateIntelPanel(v);
        document.getElementById('intelPanel').style.display = 'flex';
        document.querySelectorAll('.vessel-card').forEach(c => c.classList.remove('active'));
        const card = document.getElementById(`card-${id}`);
        if (card) { card.classList.add('active'); card.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); }
    }
}

function updateIntelPanel(v) {
    const riskLabel = v.risk_label || 'Low';
    const color = getColorForRisk(riskLabel);
    
    document.getElementById('panelName').innerText = v.name;
    document.getElementById('panelMMSI').innerText = (v.mmsi || v.vessel_id).replace('MMSI_','');
    
    const tag = document.getElementById('panelRiskTag');
    tag.innerText = riskLabel.toUpperCase() + ' RISK';
    tag.className = 'risk-badge risk-' + riskLabel;
    tag.style.color = color;
    
    document.getElementById('panelType').innerText = (v.type || 'unknown').toUpperCase();
    document.getElementById('panelSOG').innerText = v.sog.toFixed(1);
    document.getElementById('panelCOG').innerText = Math.round(v.cog);
    
    if (v.metrics && v.metrics.tcpa_min !== -1) {
        document.getElementById('panelDCPA').innerText = v.metrics.dcpa_nm;
        document.getElementById('panelTCPA').innerText = v.metrics.tcpa_min;
        document.getElementById('panelRange').innerText = v.metrics.distance_nm || '--';
        document.getElementById('panelBearing').innerText = v.metrics.relative_bearing_deg || '--';
    } else {
        document.getElementById('panelDCPA').innerText = 'N/A';
        document.getElementById('panelTCPA').innerText = 'N/A';
        document.getElementById('panelRange').innerText = 'N/A';
        document.getElementById('panelBearing').innerText = 'N/A';
    }
    
    document.getElementById('panelSituation').innerText = v.situation_type || 'Safe';
    document.getElementById('panelRec').innerText = v.maneuver_recommendation || 'No action required';
    
    const panel = document.getElementById('intelPanel');
    panel.style.borderTopColor = color;
    
    const sitBox = document.querySelector('.situation-box');
    sitBox.style.borderLeftColor = color;
    sitBox.style.background = color + "15";
}

// Center on target
document.getElementById('btnCenterMap').addEventListener('click', () => {
    if (selectedVesselId && targetMarkers[selectedVesselId]) {
        map.flyTo(targetMarkers[selectedVesselId].getLatLng(), 12, { animate: true, duration: 1.2 });
    }
});

// Search filter
document.getElementById('searchShip').addEventListener('input', (e) => {
    const term = e.target.value.toLowerCase();
    document.querySelectorAll('.search-target').forEach(card => {
        const text = card.innerText.toLowerCase();
        const matchesSearch = text.includes(term);
        const risk = card.dataset.risk;
        const matchesFilter = (activeFilter === 'all' || risk === activeFilter);
        card.style.display = (matchesSearch && matchesFilter) ? 'flex' : 'none';
    });
});

// Risk filter buttons
document.querySelectorAll('.filter-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        activeFilter = btn.dataset.filter;
        const searchTerm = document.getElementById('searchShip').value.toLowerCase();
        document.querySelectorAll('.search-target').forEach(card => {
            const text = card.innerText.toLowerCase();
            const risk = card.dataset.risk;
            const matchesSearch = !searchTerm || text.includes(searchTerm);
            const matchesFilter = (activeFilter === 'all' || risk === activeFilter);
            card.style.display = (matchesSearch && matchesFilter) ? 'flex' : 'none';
        });
    });
});

// Boot
document.addEventListener('DOMContentLoaded', () => {
    initMap();
    initChart();
    fetchVessels();
});
