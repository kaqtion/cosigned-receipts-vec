"""Rank straight two-way stretches of about 1.2 km in LuST by morning-peak traffic (D-39, Step 2).

Corridor 1 was chosen by hand by counting how many 07:00-08:30 trips use each road. This does
the same count for every road whose two directions are numbered segments (``-R#i`` / ``--R#i``),
slides a window of contiguous segments 1.1-1.35 km long over each, keeps only near-straight ones
(end-to-end distance at least 0.85 of the length), and scores each window by its busier-to-quieter
direction: the smaller of the two directions' mean trips per segment.

Run:  python tools/choose_corridor.py --lust ../LuSTScenario [--exclude 30528] [--length 2200 2600]
          [--straight 0.85] [--write data/x.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

PEAK = (25200.0, 30600.0)      # 07:00-08:30
LENGTH = (1100.0, 1350.0)
STRAIGHT = 0.85
EDGE = re.compile(r"^(-{1,2})(\d+)#(\d+)$")


def trips_per_edge(scenario: Path) -> dict:
    counts = defaultdict(int)
    for name in ("local.0.rou.xml", "local.1.rou.xml", "local.2.rou.xml"):
        for _, el in ET.iterparse(scenario / "DUARoutes" / name):
            if el.tag != "vehicle":
                continue
            if PEAK[0] <= float(el.get("depart")) < PEAK[1]:
                route = el.find("route")
                if route is not None:
                    for e in set(route.get("edges").split()):
                        counts[e] += 1
            el.clear()
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lust", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--write", help="write the best window as a corridor json")
    ap.add_argument("--length", type=float, nargs=2, default=LENGTH, help="window length range, m")
    ap.add_argument("--straight", type=float, default=STRAIGHT)
    a = ap.parse_args()

    import sumo
    sys.path.insert(0, os.path.join(sumo.SUMO_HOME, "tools"))
    import sumolib

    scenario = Path(a.lust).resolve() / "scenario"
    net = sumolib.net.readNet(str(scenario / "lust.net.xml"))
    segments = defaultdict(dict)          # road -> {(dir, i): edge}
    for e in net.getEdges():
        m = EDGE.match(e.getID())
        if m:
            segments[m.group(2)][(m.group(1), int(m.group(3)))] = e
    counts = trips_per_edge(scenario)

    found = []
    for road, segs in segments.items():
        if road in a.exclude:
            continue
        idx = sorted({i for (d, i) in segs if ("-", i) in segs and ("--", i) in segs})
        # contiguous runs of indices whose "-" edges join end to start
        runs, run = [], []
        for i in idx:
            if run and (i != run[-1] + 1
                        or segs["-", run[-1]].getToNode() is not segs["-", i].getFromNode()):
                runs.append(run)
                run = []
            run.append(i)
        if run:
            runs.append(run)
        for run in runs:
            for s in range(len(run)):
                length = 0.0
                for t in range(s, len(run)):
                    length += segs["-", run[t]].getLength()
                    if length > a.length[1]:
                        break
                    if length < a.length[0]:
                        continue
                    window = run[s:t + 1]
                    p0 = segs["-", window[0]].getFromNode().getCoord()
                    p1 = segs["-", window[-1]].getToNode().getCoord()
                    if math.dist(p0, p1) < a.straight * length:
                        continue
                    up = sum(counts[segs["-", i].getID()] for i in window) / len(window)
                    down = sum(counts[segs["--", i].getID()] for i in window) / len(window)
                    lights = sum(segs["-", i].getToNode().getType().startswith("traffic_light")
                                 for i in window[:-1])
                    found.append((min(up, down), road, window, length, up, down, lights))

    found.sort(key=lambda f: -f[0])
    best_per_road = {}
    for f in found:
        best_per_road.setdefault(f[1], f)
    ranked = sorted(best_per_road.values(), key=lambda f: -f[0])
    print("  score  road     segments        length  trips/segment -  --   lights")
    for score, road, w, length, up, down, lights in ranked[:a.top]:
        print(f"  {score:6.0f}  {road:7s}  #{w[0]}-#{w[-1]:<10d} {length:6.0f} m  {up:8.0f} {down:6.0f}   {lights}")
    if a.write and ranked:
        _, road, w, *_ = ranked[0]
        # Same orientation as corridor 1: "forward" is the "--" direction, listed in travel order.
        forward = [f"--{road}#{i}" for i in reversed(w)]
        backward = [f"-{road}#{i}" for i in w]
        Path(a.write).write_text(json.dumps({"forward": forward, "backward": backward}, indent=1))
        print(f"  wrote {a.write}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
