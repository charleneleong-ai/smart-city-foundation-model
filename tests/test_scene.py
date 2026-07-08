import json

import h3

from sctwin.geo import Cell, center_of
from sctwin.scene.graph import build_scenegraph, drone_hotspots

ORIGIN = h3.latlng_to_cell(34.074, -118.558, 8)  # Palisades ignition


def _arrival() -> dict[str, int]:
    """A concentric burn: origin at step 0, ring-1 at step 1, ring-2 at step 2."""
    a = {ORIGIN: 0}
    for c in h3.grid_ring(ORIGIN, 1):
        a[c] = 1
    for c in h3.grid_ring(ORIGIN, 2):
        a[c] = 2
    return a


def test_front_is_the_just_ignited_ring_the_rest_is_burnt_cell():
    g = build_scenegraph(_arrival(), step=1)
    kinds = {n.id: n.kind for n in g.nodes if n.kind in ("cell", "fire_front")}
    assert kinds[ORIGIN] == "cell"  # ignited at step 0 -> behind the front now
    assert (
        kinds[next(iter(h3.grid_ring(ORIGIN, 1)))] == "fire_front"
    )  # ignited at step 1 = the front
    assert all(
        n.attrs["arrival_step"] <= 1 for n in g.by_kind("cell") + g.by_kind("fire_front")
    )  # nothing from the future


def test_spread_edges_follow_ignition_order():
    spread = {
        (e.src, e.dst)
        for e in build_scenegraph(_arrival(), step=2).edges
        if e.relation == "spread_to"
    }
    ring1 = set(h3.grid_ring(ORIGIN, 1))
    assert any(
        src == ORIGIN and dst in ring1 for src, dst in spread
    )  # origin (0) -> its ring-1 neighbours (1)


def test_drone_hotspots_feed_grounds_the_graph():
    arr = _arrival()
    hots = drone_hotspots(arr, step=2)
    assert hots and all(0.0 <= h["intensity"] <= 1.0 for h in hots)
    intensity = {h["id"]: h["intensity"] for h in hots}
    assert intensity[next(iter(h3.grid_ring(ORIGIN, 2)))] > intensity.get(
        ORIGIN, 0.0
    )  # fresh front hotter than cooling core
    g = build_scenegraph(arr, step=2, hotspots=hots)
    assert g.by_kind("hotspot")
    assert any(e.relation == "detected" for e in g.edges)


def test_firefighter_is_deployed_and_threatened_when_on_the_front():
    arr = _arrival()
    flat, flon = center_of(
        Cell(next(iter(h3.grid_ring(ORIGIN, 1))), 8)
    )  # sit a firefighter on a step-1 front cell
    g = build_scenegraph(
        arr, step=1, firefighters=[{"id": "FF-01", "lat": flat, "lon": flon, "risk": 0.4}]
    )
    assert g.by_kind("firefighter")
    assert any(e.src == "ff:FF-01" and e.relation == "deployed_at" for e in g.edges)
    assert any(
        e.dst == "ff:FF-01" and e.relation == "threatens" for e in g.edges
    )  # the front cell it stands on threatens it


def test_res4_sectors_contain_their_res8_cells():
    g = build_scenegraph(_arrival(), step=2)
    assert g.by_kind("sector") and all(s.attrs["res"] == 4 for s in g.by_kind("sector"))
    assert any(e.relation == "contains" for e in g.edges)


def test_scenegraph_serialises_with_the_expected_contract():
    arr = _arrival()
    payload = json.loads(
        json.dumps(build_scenegraph(arr, step=1, hotspots=drone_hotspots(arr, 1)).to_dict())
    )
    assert set(payload["edges"][0]) == {
        "src",
        "dst",
        "rel",
        "w",
    }  # relation->rel, weight->w renames
    node = payload["nodes"][0]
    assert {"id", "kind", "lat", "lon"} <= set(node) and isinstance(
        node["lat"], float
    )  # node shape + coords kept
