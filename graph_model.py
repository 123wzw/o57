from __future__ import annotations

import bisect
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class PatentNode:
    patent_id: str
    timestamp: float
    metadata: Dict = field(default_factory=dict)

    def __hash__(self):
        return hash(self.patent_id)

    def __eq__(self, other):
        if not isinstance(other, PatentNode):
            return NotImplemented
        return self.patent_id == other.patent_id


@dataclass
class CitationEdge:
    source_id: str
    target_id: str
    timestamp: float
    weight: float = 1.0

    def __hash__(self):
        return hash((self.source_id, self.target_id, self.timestamp))


class GraphSnapshot:
    def __init__(self, timestamp: float):
        self.timestamp = timestamp
        self.nodes: Dict[str, PatentNode] = {}
        self.adj_out: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        self.adj_in: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        self._edge_set: Set[Tuple[str, str]] = set()

    def add_node(self, node: PatentNode):
        self.nodes[node.patent_id] = node

    def add_edge(self, edge: CitationEdge):
        if (edge.source_id, edge.target_id) in self._edge_set:
            return
        if edge.source_id not in self.nodes or edge.target_id not in self.nodes:
            return
        self._edge_set.add((edge.source_id, edge.target_id))
        self.adj_out[edge.source_id].append((edge.target_id, edge.weight))
        self.adj_in[edge.target_id].append((edge.source_id, edge.weight))

    def out_degree(self, node_id: str) -> int:
        return len(self.adj_out.get(node_id, []))

    def in_degree(self, node_id: str) -> int:
        return len(self.adj_in.get(node_id, []))

    def out_neighbors(self, node_id: str) -> List[Tuple[str, float]]:
        return self.adj_out.get(node_id, [])

    def in_neighbors(self, node_id: str) -> List[Tuple[str, float]]:
        return self.adj_in.get(node_id, [])

    def get_node(self, node_id: str) -> Optional[PatentNode]:
        return self.nodes.get(node_id)

    def all_node_ids(self) -> List[str]:
        return list(self.nodes.keys())

    def edge_count(self) -> int:
        return len(self._edge_set)

    def node_count(self) -> int:
        return len(self.nodes)


class DynamicGraph:
    def __init__(self):
        self.nodes: Dict[str, PatentNode] = {}
        self.edges: List[CitationEdge] = []
        self._node_timestamps: List[float] = []
        self._node_ids_by_time: List[str] = []
        self._edge_timestamps: List[float] = []
        self._sorted: bool = False

    def add_patent(self, patent_id: str, timestamp: float, metadata: Optional[Dict] = None):
        if patent_id in self.nodes:
            return
        node = PatentNode(patent_id=patent_id, timestamp=timestamp, metadata=metadata or {})
        self.nodes[patent_id] = node
        self._node_timestamps.append(timestamp)
        self._node_ids_by_time.append(patent_id)
        self._sorted = False

    def add_citation(self, source_id: str, target_id: str, timestamp: float, weight: float = 1.0):
        if source_id not in self.nodes or target_id not in self.nodes:
            raise ValueError(f"Node {source_id} or {target_id} not found in graph")
        if timestamp < self.nodes[source_id].timestamp or timestamp < self.nodes[target_id].timestamp:
            raise ValueError("Citation timestamp cannot precede node timestamps")
        edge = CitationEdge(
            source_id=source_id, target_id=target_id,
            timestamp=timestamp, weight=weight
        )
        self.edges.append(edge)
        self._edge_timestamps.append(timestamp)
        self._sorted = False

    def _ensure_sorted(self):
        if self._sorted:
            return
        node_pairs = list(zip(self._node_timestamps, self._node_ids_by_time))
        node_pairs.sort(key=lambda x: x[0])
        self._node_timestamps = [p[0] for p in node_pairs]
        self._node_ids_by_time = [p[1] for p in node_pairs]

        edge_pairs = list(zip(self._edge_timestamps, self.edges))
        edge_pairs.sort(key=lambda x: x[0])
        self._edge_timestamps = [p[0] for p in edge_pairs]
        self.edges = [p[1] for p in edge_pairs]
        self._sorted = True

    def snapshot_at(self, timestamp: float) -> GraphSnapshot:
        self._ensure_sorted()
        snapshot = GraphSnapshot(timestamp)

        node_idx = bisect.bisect_right(self._node_timestamps, timestamp)
        for i in range(node_idx):
            nid = self._node_ids_by_time[i]
            snapshot.add_node(self.nodes[nid])

        edge_idx = bisect.bisect_right(self._edge_timestamps, timestamp)
        for i in range(edge_idx):
            snapshot.add_edge(self.edges[i])

        return snapshot

    def snapshot_range(self, start: float, end: float) -> GraphSnapshot:
        self._ensure_sorted()
        snapshot = GraphSnapshot(end)

        node_start = bisect.bisect_left(self._node_timestamps, start)
        node_end = bisect.bisect_right(self._node_timestamps, end)
        for i in range(node_start, node_end):
            nid = self._node_ids_by_time[i]
            snapshot.add_node(self.nodes[nid])

        edge_start = bisect.bisect_left(self._edge_timestamps, start)
        edge_end = bisect.bisect_right(self._edge_timestamps, end)
        for i in range(edge_start, edge_end):
            snapshot.add_edge(self.edges[i])

        return snapshot

    def time_points(self, interval: Optional[float] = None) -> List[float]:
        self._ensure_sorted()
        if not self._edge_timestamps:
            return []
        if interval is None:
            return sorted(set(self._node_timestamps + self._edge_timestamps))
        t_min = self._node_timestamps[0] if self._node_timestamps else 0
        t_max = max(self._edge_timestamps[-1], self._node_timestamps[-1]) if self._node_timestamps else 0
        points = []
        t = t_min
        while t <= t_max:
            points.append(t)
            t += interval
        return points

    def node_timestamp(self, patent_id: str) -> Optional[float]:
        node = self.nodes.get(patent_id)
        return node.timestamp if node else None

    def node_count(self) -> int:
        return len(self.nodes)

    def edge_count(self) -> int:
        return len(self.edges)

    def get_node(self, patent_id: str) -> Optional[PatentNode]:
        return self.nodes.get(patent_id)
