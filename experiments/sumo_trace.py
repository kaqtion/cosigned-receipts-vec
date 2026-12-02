"""Record real traffic on one stretch of the LuST scenario, for replay by the simulator (D-39).

Runs SUMO on the Luxembourg SUMO Traffic scenario from 06:00 to 08:30 (the first 90 minutes
fill the empty network), records every car on the stretch named in ``data/lust_corridor.json``,
and writes ``data/lust_corridor.csv.gz``: one row per car per second from 07:30, with its
position along the stretch, speed and direction.

The stretch is the busiest straight two-way main road of about 1.2 km in the scenario, chosen
by counting how many 07:00-08:30 trips use each road: 16 edges, 5 traffic lights.

Needs SUMO (``pip install eclipse-sumo``) and a copy of the scenario
(``git clone --depth 1 https://github.com/lcodeca/LuSTScenario``). On Windows with Smart App
Control on, SUMO is blocked; the GitHub workflow ``sumo-trace`` runs this on Linux instead.

Run:  python experiments/sumo_trace.py --lust path/to/LuSTScenario
      python experiments/sumo_trace.py --lust ../LuSTScenario --corridor data/lust_corridor2.json --out data/lust_corridor2.csv.gz
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORRIDOR = ROOT / "data" / "lust_corridor.json"
OUT = ROOT / "data" / "lust_corridor.csv.gz"
BEGIN, KEEP_FROM, END = 21600, 27000, 30600
MAX_GAP_S = 3


def offsets(net, chain):
    """Metres from the start of the chain to the start of each edge, and of each junction
    lane joining two consecutive edges."""
    out, at = {}, 0.0
    for a, b in zip(chain, chain[1:] + [None]):
        edge = net.getEdge(a)
        out[a] = at
        at += edge.getLength()
        if b is not None:
            for conn in edge.getConnections(net.getEdge(b)):
                via = conn.getViaLaneID()
                if via:
                    out.setdefault(via.rsplit("_", 1)[0], at)
    return out, at


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lust", required=True, help="the cloned LuSTScenario folder")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--corridor", default=str(CORRIDOR), help="stretch to record (json)")
    args = parser.parse_args()

    import sumo
    sys.path.insert(0, os.path.join(sumo.SUMO_HOME, "tools"))
    import sumolib

    scenario = Path(args.lust).resolve() / "scenario"
    net = sumolib.net.readNet(str(scenario / "lust.net.xml"))
    corridor = json.loads(Path(args.corridor).read_text())
    fwd, length = offsets(net, corridor["forward"])
    back, _ = offsets(net, corridor["backward"])

    work = Path(tempfile.mkdtemp())
    (work / "edges.txt").write_text("".join(f"edge:{e}\n" for e in list(fwd) + list(back)))
    fcd = work / "fcd.xml"
    cmd = [os.path.join(sumo.SUMO_HOME, "bin", "sumo"), "-c", str(scenario / "dua.static.sumocfg"),
           "--begin", str(BEGIN), "--end", str(END), "--no-step-log", "true",
           "--verbose", "false", "--log", str(work / "sumo.log"),
           "--summary-output", str(work / "summary.xml"),
           "--tripinfo-output", str(work / "tripinfo.xml"),
           "--additional-files", "vtypes.add.xml,busstops.add.xml,tll.static.xml",
           "--fcd-output", str(fcd),
           "--fcd-output.filter-edges.input-file", str(work / "edges.txt")]
    print("running SUMO", BEGIN, "->", END, flush=True)
    subprocess.run(cmd, check=True, cwd=scenario)

    # vehicle -> {second: (x, speed, heading)}
    tracks = defaultdict(dict)
    for _, el in ET.iterparse(fcd):
        if el.tag != "timestep":
            continue
        t = int(float(el.get("time")))
        if t >= KEEP_FROM:
            for v in el.iter("vehicle"):
                edge = v.get("lane").rsplit("_", 1)[0]
                pos, speed = float(v.get("pos")), float(v.get("speed"))
                if edge in fwd:
                    tracks[v.get("id")][t] = (fwd[edge] + pos, speed, 1)
                elif edge in back:
                    tracks[v.get("id")][t] = (length - (back[edge] + pos), speed, -1)
        el.clear()

    rows = []
    for vid, samples in tracks.items():
        times = sorted(samples)
        for a, b in zip(times, times[1:] + [None]):
            x, s, h = samples[a]
            rows.append((a, vid, x, s, h))
            # A car crossing a junction lane we do not record vanishes for a second or two;
            # fill short gaps so it is not counted as leaving and coming back.
            if b is not None and 1 < b - a <= MAX_GAP_S and samples[b][2] == h:
                x2 = samples[b][0]
                for k in range(1, b - a):
                    rows.append((a + k, vid, x + (x2 - x) * k / (b - a), s, h))
    rows.sort()
    with gzip.open(args.out, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "id", "x", "speed", "heading"])
        for t, vid, x, s, h in rows:
            w.writerow([t, vid, f"{min(max(x, 0.0), length):.1f}", f"{s:.2f}", h])
    per_second = defaultdict(int)
    for t, *_ in rows:
        per_second[t] += 1
    print(f"wrote {args.out}: {len(rows)} rows, {len(tracks)} cars, stretch {length:.0f} m, "
          f"{sum(per_second.values()) / max(1, len(per_second)):.0f} cars on it on average")
    return 0


if __name__ == "__main__":
    sys.exit(main())
