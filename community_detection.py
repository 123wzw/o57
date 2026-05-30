from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Optional

from graph_model import GraphSnapshot


@dataclass
class Community:
    id: str
    nodes: Set[str] = field(default_factory=set)
    size: int = 0
    internal_degree: float = 0.0
    total_degree: float = 0.0
    color: str = "#FF6B6B"
    position: Tuple[float, float] = (0.0, 0.0)

    def add_node(self, node_id: str, node_degree: float, internal_contrib: float):
        self.nodes.add(node_id)
        self.size += 1
        self.total_degree += node_degree
        self.internal_degree += internal_contrib

    def remove_node(self, node_id: str, node_degree: float, internal_contrib: float):
        self.nodes.discard(node_id)
        self.size -= 1
        self.total_degree -= node_degree
        self.internal_degree -= internal_contrib


@dataclass
class CommunitySnapshot:
    timestamp: float
    modularity: float
    communities: List[Community]
    node_to_community: Dict[str, str]


COMMUNITY_COLORS = [
    "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4",
    "#FFEAA7", "#DDA0DD", "#98D8C8", "#F7DC6F",
    "#BB8FCE", "#85C1E9", "#F8B500", "#00CED1",
]


class LouvainCommunityDetector:
    def __init__(
        self,
        resolution: float = 1.0,
        max_iter: int = 10,
        tol: float = 1e-4,
        seed: Optional[int] = 42,
    ):
        self.resolution = resolution
        self.max_iter = max_iter
        self.tol = tol
        if seed is not None:
            random.seed(seed)

    def _build_adjacency(self, snapshot: GraphSnapshot) -> Dict[str, Dict[str, float]]:
        adj: Dict[str, Dict[str, float]] = defaultdict(dict)
        for node in snapshot.all_node_ids():
            if node not in adj:
                adj[node] = {}
        for src in snapshot.all_node_ids():
            for tgt, w in snapshot.out_neighbors(src):
                adj[src][tgt] = adj[src].get(tgt, 0.0) + w
                adj[tgt][src] = adj[tgt].get(src, 0.0) + w
        return dict(adj)

    def _compute_node_degrees(
        self,
        adj: Dict[str, Dict[str, float]],
        nodes: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        degrees = {}
        for node, neighbors in adj.items():
            degrees[node] = sum(neighbors.values())
        if nodes is not None:
            for node in nodes:
                if node not in degrees:
                    degrees[node] = 0.0
        return degrees

    def _phase1_move_nodes(
        self,
        nodes: List[str],
        adj: Dict[str, Dict[str, float]],
        node_to_comm: Dict[str, int],
        communities: Dict[int, Community],
        total_weight: float,
        degrees: Dict[str, float],
    ) -> bool:
        improved = False
        node_order = nodes.copy()
        random.shuffle(node_order)

        for node in node_order:
            curr_comm = node_to_comm[node]
            if node not in adj:
                continue

            neighbors = adj[node]
            node_deg = degrees[node]

            comm_links: Dict[int, float] = defaultdict(float)
            for nbr, weight in neighbors.items():
                comm_links[node_to_comm[nbr]] += weight

            curr_community = communities[curr_comm]
            curr_internal = curr_community.internal_degree
            curr_total = curr_community.total_degree

            curr_community.remove_node(node, node_deg, comm_links.get(curr_comm, 0.0) * 2)

            best_comm = curr_comm
            best_gain = 0.0

            for neighbor_comm, link_weight in comm_links.items():
                if neighbor_comm == curr_comm:
                    continue

                other_comm = communities[neighbor_comm]
                other_total = other_comm.total_degree

                delta_Q = link_weight - (node_deg * other_total) / (2 * total_weight)
                delta_Q *= self.resolution

                if delta_Q > best_gain:
                    best_gain = delta_Q
                    best_comm = neighbor_comm

            if best_comm != curr_comm and best_gain > self.tol:
                best_community = communities[best_comm]
                best_community.add_node(
                    node, node_deg, comm_links.get(best_comm, 0.0) * 2
                )
                node_to_comm[node] = best_comm
                improved = True
            else:
                curr_community.add_node(
                    node, node_deg, comm_links.get(curr_comm, 0.0) * 2
                )

        return improved

    def _phase2_aggregate(
        self,
        nodes: List[str],
        adj: Dict[str, Dict[str, float]],
        node_to_comm: Dict[str, int],
    ) -> Tuple[List[str], Dict[str, Dict[str, float]], Dict[str, int], Dict[int, str]]:
        comm_to_new_node: Dict[int, str] = {}
        new_node_to_orig: Dict[str, List[str]] = defaultdict(list)

        for node in nodes:
            comm = node_to_comm[node]
            if comm not in comm_to_new_node:
                comm_to_new_node[comm] = f"meta_{comm}"
            new_node_to_orig[comm_to_new_node[comm]].append(node)

        new_adj: Dict[str, Dict[str, float]] = defaultdict(dict)
        for comm in comm_to_new_node:
            meta_node = comm_to_new_node[comm]
            new_adj[meta_node] = {}
        for src in nodes:
            src_meta = comm_to_new_node[node_to_comm[src]]
            for tgt, weight in adj[src].items():
                tgt_meta = comm_to_new_node[node_to_comm[tgt]]
                if src_meta != tgt_meta:
                    new_adj[src_meta][tgt_meta] = (
                        new_adj[src_meta].get(tgt_meta, 0.0) + weight
                    )

        new_nodes = list(comm_to_new_node.values())
        new_node_to_comm = {n: i for i, n in enumerate(new_nodes)}

        return new_nodes, dict(new_adj), new_node_to_comm, comm_to_new_node

    def _compute_modularity(
        self,
        nodes: List[str],
        adj: Dict[str, Dict[str, float]],
        node_to_comm: Dict[str, int],
        total_weight: float,
        degrees: Dict[str, float],
    ) -> float:
        if total_weight == 0:
            return 0.0

        comm_total_deg: Dict[int, float] = defaultdict(float)
        comm_internal: Dict[int, float] = defaultdict(float)

        for node in nodes:
            comm = node_to_comm[node]
            comm_total_deg[comm] += degrees[node]
            for nbr, w in adj[node].items():
                if node_to_comm[nbr] == comm and node < nbr:
                    comm_internal[comm] += w * 2

        Q = 0.0
        for comm in set(node_to_comm.values()):
            internal = comm_internal[comm]
            total = comm_total_deg[comm]
            Q += (internal / (2 * total_weight)) - self.resolution * (
                total / (2 * total_weight)
            ) ** 2

        return Q

    def detect(self, snapshot: GraphSnapshot) -> Tuple[Dict[str, str], float]:
        nodes = snapshot.all_node_ids()
        if not nodes:
            return {}, 0.0

        adj = self._build_adjacency(snapshot)
        degrees = self._compute_node_degrees(adj, nodes)
        total_weight = sum(degrees.values()) / 2

        node_to_comm = {n: i for i, n in enumerate(nodes)}
        orig_node_to_comm = {n: node_to_comm[n] for n in nodes}

        best_Q = -1.0

        for level in range(self.max_iter):
            communities: Dict[int, Community] = {}
            for node in nodes:
                comm = node_to_comm[node]
                if comm not in communities:
                    communities[comm] = Community(id=str(comm))
                communities[comm].add_node(
                    node, degrees[node], 0.0
                )

            improved = True
            phase_iter = 0
            while improved and phase_iter < 10:
                improved = self._phase1_move_nodes(
                    nodes, adj, node_to_comm, communities, total_weight, degrees
                )
                phase_iter += 1

            curr_Q = self._compute_modularity(
                nodes, adj, node_to_comm, total_weight, degrees
            )

            if curr_Q <= best_Q + self.tol:
                break

            best_Q = curr_Q

            for orig_node in snapshot.all_node_ids():
                if orig_node in node_to_comm:
                    orig_node_to_comm[orig_node] = node_to_comm[orig_node]

            nodes, adj, new_node_to_comm, meta_map = self._phase2_aggregate(
                nodes, adj, node_to_comm
            )

            for orig_node in snapshot.all_node_ids():
                curr_comm = orig_node_to_comm[orig_node]
                meta_key = f"meta_{curr_comm}"
                if meta_key in new_node_to_comm:
                    orig_node_to_comm[orig_node] = new_node_to_comm[meta_key]

            node_to_comm = new_node_to_comm
            degrees = self._compute_node_degrees(adj, nodes)
            total_weight = sum(degrees.values()) / 2

            if len(nodes) <= 1:
                break

        final_comm = {}
        comm_counter = 0
        comm_id_map: Dict[int, str] = {}

        for orig_node in snapshot.all_node_ids():
            comm_id = orig_node_to_comm[orig_node]
            if comm_id not in comm_id_map:
                comm_id_map[comm_id] = f"C{comm_counter:03d}"
                comm_counter += 1
            final_comm[orig_node] = comm_id_map[comm_id]

        return final_comm, best_Q


class ForceDirectedLayout:
    def __init__(
        self,
        iterations: int = 100,
        k_factor: float = 10.0,
        cooling_rate: float = 0.95,
        init_temp: float = 10.0,
    ):
        self.iterations = iterations
        self.k_factor = k_factor
        self.cooling_rate = cooling_rate
        self.init_temp = init_temp

    def layout(
        self,
        snapshot: GraphSnapshot,
        node_to_comm: Dict[str, str],
        prev_positions: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Dict[str, Tuple[float, float]]:
        nodes = snapshot.all_node_ids()
        n = len(nodes)
        if n == 0:
            return {}

        comm_set = set(node_to_comm.values())
        comm_list = list(comm_set)
        comm_to_idx = {c: i for i, c in enumerate(comm_list)}

        positions: Dict[str, Tuple[float, float]] = {}

        if prev_positions:
            for node in nodes:
                if node in prev_positions:
                    positions[node] = prev_positions[node]
                else:
                    positions[node] = (
                        random.uniform(0.1, 0.9),
                        random.uniform(0.1, 0.9),
                    )
        else:
            for i, node in enumerate(nodes):
                angle = 2 * 3.14159 * i / n
                radius = 0.3 + 0.2 * random.random()
                positions[node] = (
                    0.5 + radius * (angle * 0.3),
                    0.5 + radius * (angle * 0.3),
                )

        area = 1.0
        k = self.k_factor * (area / max(n, 1)) ** 0.5

        temp = self.init_temp
        min_x, max_x = 0.05, 0.95
        min_y, max_y = 0.05, 0.95

        comm_centers: Dict[str, Tuple[float, float]] = {}
        for comm in comm_list:
            comm_nodes = [n for n in nodes if node_to_comm.get(n) == comm]
            if comm_nodes:
                cx = sum(positions[n][0] for n in comm_nodes) / len(comm_nodes)
                cy = sum(positions[n][1] for n in comm_nodes) / len(comm_nodes)
                comm_centers[comm] = (cx, cy)
            else:
                comm_centers[comm] = (random.random(), random.random())

        for iteration in range(self.iterations):
            forces_x: Dict[str, float] = {n: 0.0 for n in nodes}
            forces_y: Dict[str, float] = {n: 0.0 for n in nodes}

            for i, n1 in enumerate(nodes):
                for n2 in nodes[i + 1:]:
                    dx = positions[n1][0] - positions[n2][0]
                    dy = positions[n1][1] - positions[n2][1]
                    dist_sq = dx * dx + dy * dy
                    dist = (dist_sq) ** 0.5 + 0.01

                    repulse = k * k / dist
                    fx = (dx / dist) * repulse
                    fy = (dy / dist) * repulse

                    forces_x[n1] += fx
                    forces_y[n1] += fy
                    forces_x[n2] -= fx
                    forces_y[n2] -= fy

            for src in nodes:
                for tgt, w in snapshot.out_neighbors(src):
                    if tgt not in positions:
                        continue
                    dx = positions[src][0] - positions[tgt][0]
                    dy = positions[src][1] - positions[tgt][1]
                    dist = (dx * dx + dy * dy) ** 0.5 + 0.01

                    attract = dist / k * (1 + w * 0.5)
                    fx = (dx / dist) * attract
                    fy = (dy / dist) * attract

                    forces_x[src] -= fx
                    forces_y[src] -= fy
                    forces_x[tgt] += fx
                    forces_y[tgt] += fy

            for comm in comm_list:
                cx, cy = comm_centers[comm]
                comm_nodes = [n for n in nodes if node_to_comm.get(n) == comm]
                for n in comm_nodes:
                    dx = cx - positions[n][0]
                    dy = cy - positions[n][1]
                    dist = (dx * dx + dy * dy) ** 0.5 + 0.01

                    cohesion = dist * 0.1
                    fx = (dx / dist) * cohesion
                    fy = (dy / dist) * cohesion

                    forces_x[n] += fx
                    forces_y[n] += fy

            for other in comm_list:
                for other2 in comm_list:
                    if other >= other2:
                        continue
                    dx = comm_centers[other][0] - comm_centers[other2][0]
                    dy = comm_centers[other][1] - comm_centers[other2][1]
                    dist_sq = dx * dx + dy * dy
                    dist = (dist_sq) ** 0.5 + 0.01

                    repulse = k * k * 2 / dist
                    fx = (dx / dist) * repulse
                    fy = (dy / dist) * repulse

                    comm_nodes1 = [n for n in nodes if node_to_comm.get(n) == other]
                    comm_nodes2 = [n for n in nodes if node_to_comm.get(n) == other2]
                    for n in comm_nodes1:
                        forces_x[n] += fx * 0.1
                        forces_y[n] += fy * 0.1
                    for n in comm_nodes2:
                        forces_x[n] -= fx * 0.1
                        forces_y[n] -= fy * 0.1

            for node in nodes:
                fx = forces_x[node]
                fy = forces_y[node]
                force_mag = (fx * fx + fy * fy) ** 0.5 + 0.01
                max_move = temp

                move_x = (fx / force_mag) * min(force_mag, max_move)
                move_y = (fy / force_mag) * min(force_mag, max_move)

                new_x = positions[node][0] + move_x * 0.01
                new_y = positions[node][1] + move_y * 0.01

                new_x = max(min_x, min(max_x, new_x))
                new_y = max(min_y, min(max_y, new_y))

                positions[node] = (new_x, new_y)

            for comm in comm_list:
                comm_nodes = [n for n in nodes if node_to_comm.get(n) == comm]
                if comm_nodes:
                    cx = sum(positions[n][0] for n in comm_nodes) / len(comm_nodes)
                    cy = sum(positions[n][1] for n in comm_nodes) / len(comm_nodes)
                    comm_centers[comm] = (cx, cy)

            temp *= self.cooling_rate

        return positions


class CommunityEvolutionTracker:
    def __init__(self, match_threshold: float = 0.6):
        self.match_threshold = match_threshold
        self.color_index = 0
        self.community_colors: Dict[str, str] = {}

    def _get_color(self, comm_id: str) -> str:
        if comm_id not in self.community_colors:
            self.community_colors[comm_id] = COMMUNITY_COLORS[
                self.color_index % len(COMMUNITY_COLORS)
            ]
            self.color_index += 1
        return self.community_colors[comm_id]

    def _compute_overlap(
        self, nodes1: Set[str], nodes2: Set[str]
    ) -> float:
        if not nodes1 or not nodes2:
            return 0.0
        intersection = len(nodes1 & nodes2)
        union = len(nodes1 | nodes2)
        return intersection / union if union > 0 else 0.0

    def track_evolution(
        self,
        snapshots: List[Tuple[float, Dict[str, str]]],
    ) -> List[CommunitySnapshot]:
        if not snapshots:
            return []

        results = []
        prev_communities: Dict[str, Set[str]] = {}
        prev_id_map: Dict[str, str] = {}

        for timestamp, node_to_comm in snapshots:
            curr_communities: Dict[str, Set[str]] = defaultdict(set)
            for node, comm in node_to_comm.items():
                curr_communities[comm].add(node)

            new_id_map: Dict[str, str] = {}
            match_scores: Dict[Tuple[str, str], float] = {}

            for prev_id, prev_nodes in prev_communities.items():
                for curr_id, curr_nodes in curr_communities.items():
                    overlap = self._compute_overlap(prev_nodes, curr_nodes)
                    if overlap >= self.match_threshold:
                        match_scores[(prev_id, curr_id)] = overlap

            used_prev = set()
            used_curr = set()

            sorted_matches = sorted(
                match_scores.items(), key=lambda x: x[1], reverse=True
            )
            for (prev_id, curr_id), score in sorted_matches:
                if prev_id in used_prev or curr_id in used_curr:
                    continue
                new_id_map[curr_id] = prev_id
                used_prev.add(prev_id)
                used_curr.add(curr_id)

            for curr_id in curr_communities.keys():
                if curr_id not in new_id_map:
                    new_id_map[curr_id] = f"C{len(self.community_colors):03d}"

            final_node_to_comm = {}
            final_communities: Dict[str, Community] = {}

            for old_curr_id, nodes in curr_communities.items():
                new_id = new_id_map[old_curr_id]
                final_communities[new_id] = Community(
                    id=new_id,
                    nodes=nodes,
                    size=len(nodes),
                    color=self._get_color(new_id),
                )
                for node in nodes:
                    final_node_to_comm[node] = new_id

            comm_list = list(final_communities.values())

            results.append(
                CommunitySnapshot(
                    timestamp=timestamp,
                    modularity=0.0,
                    communities=comm_list,
                    node_to_community=final_node_to_comm,
                )
            )

            prev_communities = {
                new_id: curr_communities[old_id]
                for old_id, new_id in new_id_map.items()
            }
            prev_id_map = new_id_map

        return results
