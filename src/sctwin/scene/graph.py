"""Spatial scenegraph over the urban twin — the structured 3D context a VLM grounds on.

Extracts physical entities and their relations from the live twin signals (fire front, deployed
crew, exits, drone detections) into a graph: nodes are placed in space (lat/lon + H3 cell), edges
are spatial/semantic relations (fire propagation, deployed-at, threatens, drone-detected) plus an
H3 res8->res4 containment hierarchy. This is what a vision-language model reasons over for open-ended
situational-awareness queries — and, being derived from the physics twin, it is also the ground
truth those answers are verified against (the verification-first thesis, applied to spatial VLMs).
"""

from dataclasses import dataclass, field

import h3

from sctwin.geo import Cell, cell_of, center_of, haversine_km

THREAT_KM = 0.8  # a front cell "threatens" crew/exits within this radius (~one res8 cell across)
MACRO_RES = 4  # res8 micro cell -> res4 macro "sector" for the spatial hierarchy


@dataclass(frozen=True)
class Node:
    id: str
    kind: str  # cell | fire_front | firefighter | exit | hotspot | sector
    lat: float
    lon: float
    attrs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    relation: str  # spread_to | deployed_at | threatens | detected | contains
    weight: float = 1.0


@dataclass
class SceneGraph:
    nodes: list[Node]
    edges: list[Edge]

    def by_kind(self, kind: str) -> list[Node]:
        return [n for n in self.nodes if n.kind == kind]

    def neighbors(self, node_id: str, relation: str | None = None) -> list[str]:
        return [
            e.dst
            for e in self.edges
            if e.src == node_id and (relation is None or e.relation == relation)
        ]

    def to_dict(self) -> dict:
        """Flat JSON — the structured context handed to a VLM (and serialised for the benchmark)."""
        return {
            "nodes": [
                {
                    "id": n.id,
                    "kind": n.kind,
                    "lat": round(n.lat, 6),
                    "lon": round(n.lon, 6),
                    **n.attrs,
                }
                for n in self.nodes
            ],
            "edges": [
                {"src": e.src, "dst": e.dst, "rel": e.relation, "w": e.weight} for e in self.edges
            ],
        }


def drone_hotspots(
    arrival: dict[str, int], step: int, *, min_intensity: float = 0.25
) -> list[dict]:
    """Synthetic aerial-IR drone feed: per cell burning by `step`, a thermal detection whose intensity
    peaks at the just-ignited front and cools behind it — what a drone's IR camera would see. The shape
    (id, lat, lon, intensity, frame) is box-ready: swap this for a real detection stream keyed on
    (lat, lon, time, frame). These become `hotspot` nodes grounding the graph in observed vision."""
    if not arrival:
        return []
    res = h3.get_resolution(next(iter(arrival)))  # match the fire cells' own resolution
    maxstep = max(arrival.values()) or 1
    hots = []
    for c, s in arrival.items():
        if s > step:
            continue
        intensity = max(
            0.0, 1.0 - (step - s) / maxstep * 1.5
        )  # front hottest; decays with age behind it
        if intensity >= min_intensity:
            lat, lon = center_of(Cell(c, res))
            hots.append(
                {
                    "id": c,
                    "lat": lat,
                    "lon": lon,
                    "intensity": round(intensity, 3),
                    "frame": f"drone/f{step:03d}",
                }
            )
    return hots


def build_scenegraph(
    arrival: dict[str, int],
    step: int,
    *,
    firefighters: list[dict] | None = None,
    exits: list[tuple[float, float]] | None = None,
    hotspots: list[dict] | None = None,
) -> SceneGraph:
    """Scenegraph of the twin at CA `step`: fire cells + data-grounded propagation edges, deployed crew
    (deployed-at + threatened-by), exits, drone hotspots (detected), and an H3 micro->res4 hierarchy.
    `firefighters` are dicts with id/lat/lon(/risk/role); `exits` are (lat, lon); `hotspots` come from
    `drone_hotspots` (or a real feed). Resolution is taken from the H3 cells themselves."""
    res = h3.get_resolution(next(iter(arrival))) if arrival else 8
    nodes: list[Node] = []
    edges: list[Edge] = []
    burning = {c: s for c, s in arrival.items() if s <= step}
    front = {c for c, s in burning.items() if s == step}

    front_centers: dict[str, tuple[float, float]] = {}
    for c, s in burning.items():  # nodes, propagation edges, and the front-center cache in one pass
        lat, lon = center_of(Cell(c, res))
        nodes.append(Node(c, "fire_front" if c in front else "cell", lat, lon, {"arrival_step": s}))
        if c in front:
            front_centers[c] = (lat, lon)
        for nb in h3.grid_disk(c, 1):  # c ignited an adjacent cell one step later
            if nb != c and burning.get(nb) == s + 1:
                edges.append(Edge(c, nb, "spread_to"))

    for ff in firefighters or []:
        nid = f"ff:{ff['id']}"
        nodes.append(
            Node(
                nid,
                "firefighter",
                ff["lat"],
                ff["lon"],
                {k: ff[k] for k in ("risk", "role") if k in ff},
            )
        )
        edges.append(Edge(nid, cell_of(ff["lat"], ff["lon"], res).h3, "deployed_at"))
        edges.extend(_threat_edges(front_centers, ff["lat"], ff["lon"], nid))

    for i, (elat, elon) in enumerate(exits or []):
        nid = f"exit:{i}"
        nodes.append(Node(nid, "exit", elat, elon, {}))
        edges.extend(_threat_edges(front_centers, elat, elon, nid))

    for h in hotspots or []:  # drone detections: the observed-vision signal grounding the graph
        nid = f"hotspot:{h['id']}"
        nodes.append(
            Node(
                nid,
                "hotspot",
                h["lat"],
                h["lon"],
                {"intensity": h.get("intensity"), "frame": h.get("frame")},
            )
        )
        edges.append(Edge(nid, cell_of(h["lat"], h["lon"], res).h3, "detected"))

    seen: set[str] = set()  # H3 hierarchy: micro cell -> res4 macro sector
    for c in burning:
        parent = h3.cell_to_parent(c, MACRO_RES)
        sid = f"sector:{parent}"
        if parent not in seen:
            seen.add(parent)
            plat, plon = center_of(Cell(parent, MACRO_RES))
            nodes.append(Node(sid, "sector", plat, plon, {"res": MACRO_RES}))
        edges.append(Edge(sid, c, "contains"))

    return SceneGraph(nodes, edges)


def _threat_edges(
    front_centers: dict[str, tuple[float, float]], lat: float, lon: float, target: str
) -> list[Edge]:
    """A front cell threatens `target` (crew/exit) when within THREAT_KM; weight falls off with distance.
    Takes precomputed front-cell centers so they aren't recomputed per firefighter/exit."""
    out = []
    for c, (clat, clon) in front_centers.items():
        d = haversine_km(lat, lon, clat, clon)
        if d <= THREAT_KM:
            out.append(Edge(c, target, "threatens", round(1.0 - d / THREAT_KM, 3)))
    return out
