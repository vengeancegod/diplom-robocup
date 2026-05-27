import xml.etree.ElementTree as ET
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path

from .entities import Building, Road, Position, BuildingState

NS = {
    'rcr':   'urn:roborescue:map:gml',
    'gml':   'http://www.opengis.net/gml',
    'xlink': 'http://www.w3.org/1999/xlink',
    'scenario': 'urn:roborescue:map:scenario',
}


def _parse_nodes(root) -> Dict[str, Tuple[float, float]]:
    nodes = {}
    for node in root.findall('.//gml:Node', NS):
        node_id = node.get('{http://www.opengis.net/gml}id')
        coords_el = node.find('.//gml:coordinates', NS)
        if coords_el is not None and coords_el.text:
            x_str, y_str = coords_el.text.strip().split(',')
            nodes[node_id] = (float(x_str), float(y_str))
    return nodes


def _parse_edges(root, nodes: Dict[str, Tuple[float, float]]) -> Dict[str, Tuple[Tuple, Tuple]]:
    edges = {}
    for edge in root.findall('.//gml:Edge', NS):
        edge_id = edge.get('{http://www.opengis.net/gml}id')
        start_xy = end_xy = None
        for dn in edge.findall('gml:directedNode', NS):
            orientation = dn.get('orientation')
            href = dn.get('{http://www.w3.org/1999/xlink}href', '').lstrip('#')
            xy = nodes.get(href)
            if xy is None:
                continue
            if orientation == '-':
                start_xy = xy
            elif orientation == '+':
                end_xy = xy
        if start_xy and end_xy:
            edges[edge_id] = (start_xy, end_xy)
    return edges


def _polygon_centroid(points: List[Tuple[float, float]]) -> Tuple[float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _collect_face_points(face_el, edges: Dict) -> List[Tuple[float, float]]:
    points = []
    seen = set()
    for de in face_el.findall('gml:directedEdge', NS):
        href = de.get('{http://www.w3.org/1999/xlink}href', '').lstrip('#')
        edge = edges.get(href)
        if edge:
            for pt in edge:
                if pt not in seen:
                    seen.add(pt)
                    points.append(pt)
    return points


def _scale_coords(raw_coords: List[Tuple[float, float]],
                  x_min: float, y_min: float,
                  x_range: float, y_range: float,
                  map_width: float, map_height: float) -> List[Tuple[float, float]]:
    result = []
    for x, y in raw_coords:
        nx = (x - x_min) / x_range * map_width  if x_range > 0 else map_width / 2
        ny = (y - y_min) / y_range * map_height if y_range > 0 else map_height / 2
        result.append((nx, ny))
    return result


def load_gml_map(
    gml_path: str,
    scenario_path: Optional[str] = None,
    map_width: float = 40.0,
    map_height: float = 40.0,
) -> dict:
    gml_path = Path(gml_path)
    if not gml_path.exists():
        raise FileNotFoundError(f"GML map not found: {gml_path}")

    tree = ET.parse(gml_path)
    root = tree.getroot()

    nodes = _parse_nodes(root)
    edges = _parse_edges(root, nodes)

    all_xy = list(nodes.values())
    x_vals = [p[0] for p in all_xy]
    y_vals = [p[1] for p in all_xy]
    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)
    x_range = x_max - x_min
    y_range = y_max - y_min

    def to_pos(raw_x: float, raw_y: float) -> Position:
        nx = (raw_x - x_min) / x_range * map_width  if x_range > 0 else map_width / 2
        ny = (raw_y - y_min) / y_range * map_height if y_range > 0 else map_height / 2
        return Position(round(nx, 3), round(ny, 3))

    def loc_id_to_pos(loc_id: str) -> Optional[Position]:
        return _loc_cache.get(loc_id)

    buildings: List[Building] = []
    _loc_cache: Dict[str, Position] = {}

    for b_el in root.findall('.//rcr:building', NS):
        b_id = b_el.get('{http://www.opengis.net/gml}id')
        face = b_el.find('gml:Face', NS)
        if face is None:
            continue

        points = _collect_face_points(face, edges)
        if not points:
            continue

        cx, cy = _polygon_centroid(points)
        pos = to_pos(cx, cy)

        floors = int(face.get('{urn:roborescue:map:gml}floors', 1))
        b_code = int(face.get('{urn:roborescue:map:gml}buildingcode', 0))

        building = Building(
            id=f"b_{b_id}",
            position=pos,
            state=BuildingState.INTACT,
        )
        buildings.append(building)
        _loc_cache[b_id] = pos

    roads: List[Road] = []

    for r_el in root.findall('.//rcr:road', NS):
        r_id = r_el.get('{http://www.opengis.net/gml}id')
        face = r_el.find('gml:Face', NS)
        if face is None:
            continue

        points = _collect_face_points(face, edges)
        if len(points) < 2:
            continue

        start_pos = to_pos(*points[0])
        end_pos   = to_pos(*points[-1])

        road = Road(
            id=f"r_{r_id}",
            start=start_pos,
            end=end_pos,
            is_blocked=False,
        )
        roads.append(road)
        cx, cy = _polygon_centroid(points)
        _loc_cache[r_id] = to_pos(cx, cy)

    agent_spawns = {'ambulance': [], 'fire': [], 'police': []}
    civilian_locations: List[Position] = []

    if scenario_path:
        scenario_path = Path(scenario_path)
        if scenario_path.exists():
            stree = ET.parse(scenario_path)
            sroot = stree.getroot()

            for el in sroot:
                tag = el.tag.split('}')[-1]
                loc_id = el.get('{urn:roborescue:map:scenario}location', '')
                pos = _loc_cache.get(loc_id)
                if pos is None:
                    continue

                if tag == 'ambulanceteam':
                    agent_spawns['ambulance'].append(pos)
                elif tag == 'firebrigade':
                    agent_spawns['fire'].append(pos)
                elif tag == 'policeforce':
                    agent_spawns['police'].append(pos)
                elif tag == 'civilian':
                    civilian_locations.append(pos)

    return {
        'buildings':          buildings,
        'roads':              roads,
        'agent_spawns':       agent_spawns,
        'civilian_locations': civilian_locations,
        'map_bounds':         (x_min, y_min, x_max, y_max),
    }
