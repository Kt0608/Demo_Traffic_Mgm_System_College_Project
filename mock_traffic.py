import argparse
import bisect
import os
import random
import subprocess
import sys
import xml.etree.ElementTree as ET

if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))

try:
    import sumolib
except ImportError as exc:
    raise ImportError(
        "sumolib could not be imported. Ensure SUMO_HOME is set in your environment."
    ) from exc


# High-volume arterial approach edges feeding the 4 monitored intersections
ARTERIAL_APPROACH_EDGES = [
    "1023336853#2", "1497309185", "191495050#5", "E8",
    "1497606153#1", "1497606153#2", "191494996#1", "191494996#2",
    "191494999#0", "191495002#7", "191495034#0", "191495034#1",
    "191494993#4.47", "191495001#4", "191495045#3.26", "191774924#2",
    "191495016#1.1772", "191495043#2.317", "191495049#6.135", "320521586#9.120",
]

# Realistic Indore urban fleet mix (weights sum to 1.0)
FLEET_MIX = [
    ("mock_car", 0.45, {
        "vClass": "passenger", "accel": "2.6", "decel": "4.5", "sigma": "0.5",
        "length": "4.4", "minGap": "2.5", "maxSpeed": "16.67", "color": "0.9,0.9,0.9"
    }),
    ("mock_two_wheeler", 0.35, {
        "vClass": "motorcycle", "accel": "3.2", "decel": "5.0", "sigma": "0.6",
        "length": "2.0", "minGap": "1.2", "maxSpeed": "15.0", "guiShape": "motorcycle",
        "color": "0.2,0.7,1.0"
    }),
    ("mock_auto", 0.14, {
        "vClass": "passenger", "accel": "2.0", "decel": "4.0", "sigma": "0.65",
        "length": "2.8", "minGap": "1.5", "maxSpeed": "11.5", "color": "1.0,0.85,0.0"
    }),
    ("mock_city_bus", 0.06, {
        "vClass": "bus", "accel": "1.3", "decel": "3.5", "sigma": "0.3",
        "length": "11.5", "minGap": "3.0", "maxSpeed": "13.5", "guiShape": "bus",
        "color": "1.0,0.4,0.1"
    }),
]


def _indore_demand_multiplier(t_sec: float) -> float:
    """
    Models realistic rush-hour wave surges over a 3600s episode:
      - 0s–600s:    Warm-up flow (0.9x)
      - 600s–1500s:  Morning office/school rush surge (2.1x)
      - 1500s–2300s: Mid-day steady arterial flow (1.1x)
      - 2300s–3300s: Evening peak corridor congestion (2.4x)
      - 3300s–3600s: Cool-down taper (0.8x)
    """
    if t_sec < 600:
        return 0.9
    if t_sec < 1500:
        return 2.1
    if t_sec < 2300:
        return 1.1
    if t_sec < 3300:
        return 2.4
    return 0.8


def _resolve_duarouter() -> str:
    sumo_home = os.environ.get("SUMO_HOME", "")
    if sumo_home:
        candidate = os.path.join(sumo_home, "bin", "duarouter.exe" if os.name == "nt" else "duarouter")
        if os.path.exists(candidate):
            return candidate
    return "duarouter"


def generate_mock_traffic(
    net_file: str = "cleanedindorenetwork.net.xml",
    trips_out: str = "mock_trips.trips.xml",
    routes_out: str = "indore_traffic.rou.xml",
    duration: int = 3600,
    n_vehicles: int = 1000,
    seed: int = 42,
) -> str:
    """
    Generates realistic mock trips and compiles valid multi-hop routes into
    indore_traffic.rou.xml using duarouter.
    """
    rng = random.Random(seed)
    net = sumolib.net.readNet(net_file)

    all_drivable = [
        e.getID()
        for e in net.getEdges()
        if not e.isSpecial() and e.allows("passenger") and len(e.getOutgoing()) > 0
    ]
    if len(all_drivable) < 2:
        raise RuntimeError(f"Insufficient drivable edges found in {net_file}.")

    # Prioritize known Indore arterial approaches that exist in the network
    arterial_set = {eid for eid in ARTERIAL_APPROACH_EDGES if net.hasEdge(eid)}
    weighted_origins = []
    for eid in all_drivable:
        # Give arterial corridor approaches 3x origin probability
        weighted_origins.extend([eid] * (3 if eid in arterial_set else 1))

    # Build cumulative departure distribution across [0, duration)
    weights = [_indore_demand_multiplier(t) for t in range(duration)]
    total_w = sum(weights)
    cum_w = []
    running = 0.0
    for w in weights:
        running += w / total_w
        cum_w.append(running)

    def sample_depart() -> float:
        idx = bisect.bisect_left(cum_w, rng.random())
        return round(min(duration - 1.0, float(idx)) + rng.uniform(0.0, 0.99), 2)

    # Fleet cumulative weights
    fleet_names = [f[0] for f in FLEET_MIX]
    fleet_cum = []
    f_acc = 0.0
    for _, prob, _ in FLEET_MIX:
        f_acc += prob
        fleet_cum.append(f_acc)

    def sample_vtype() -> str:
        idx = bisect.bisect_left(fleet_cum, rng.random())
        return fleet_names[min(idx, len(fleet_names) - 1)]

    # Build trips XML
    root = ET.Element(
        "routes",
        {
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xsi:noNamespaceSchemaLocation": "http://sumo.dlr.de/xsd/routes_file.xsd",
        },
    )

    for vtype_id, _, attrs in FLEET_MIX:
        ET.SubElement(root, "vType", {"id": vtype_id, **attrs})

    departs = sorted(sample_depart() for _ in range(n_vehicles))
    for i, dep in enumerate(departs):
        src = rng.choice(weighted_origins)
        dst = rng.choice(all_drivable)
        while dst == src:
            dst = rng.choice(all_drivable)

        ET.SubElement(
            root,
            "trip",
            {
                "id": f"mock_veh_{i}",
                "type": sample_vtype(),
                "depart": f"{dep:.2f}",
                "departLane": "best",
                "departSpeed": "max",
                "from": src,
                "to": dst,
            },
        )

    ET.indent(root, space="    ")
    ET.ElementTree(root).write(trips_out, encoding="utf-8", xml_declaration=True)

    # Compile valid routes via duarouter (drops disconnected OD pairs cleanly)
    duarouter_bin = _resolve_duarouter()
    subprocess.run(
        [
            duarouter_bin,
            "-n", os.path.abspath(net_file),
            "-r", os.path.abspath(trips_out),
            "-o", os.path.abspath(routes_out),
            "--ignore-errors", "true",
            "--no-warnings", "true",
        ],
        check=True,
    )

    print(f"[MOCK TRAFFIC] Compiled realistic Indore routes -> {routes_out} (target={n_vehicles}, seed={seed})")
    return routes_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate realistic mock traffic routes for Indore SUMO")
    parser.add_argument("--net", default="cleanedindorenetwork.net.xml", help="SUMO network XML")
    parser.add_argument("--out", default="indore_traffic.rou.xml", help="Output route XML")
    parser.add_argument("--vehicles", type=int, default=1000, help="Number of mock vehicles over 3600s")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    generate_mock_traffic(
        net_file=args.net,
        routes_out=args.out,
        n_vehicles=args.vehicles,
        seed=args.seed,
    )