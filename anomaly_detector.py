from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from graph_model import DynamicGraph, GraphSnapshot


@dataclass
class ChainBreak:
    break_node_id: str
    predecessor_id: str
    expected_successor_id: str
    break_timestamp: float
    severity: float


@dataclass
class AbnormalClosure:
    path: List[str]
    closure_timestamp: float
    path_length: int
    time_span: float
    anomaly_score: float


@dataclass
class AnomalyReport:
    chain_breaks: List[ChainBreak] = field(default_factory=list)
    abnormal_closures: List[AbnormalClosure] = field(default_factory=list)
    pagerank_anomalies: Dict[str, List[Tuple[float, float]]] = field(default_factory=dict)


def _z_score(values: List[float]) -> List[float]:
    if len(values) < 2:
        return [0.0] * len(values)
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    std = math.sqrt(variance) if variance > 0 else 0.0
    if std == 0:
        return [0.0] * len(values)
    return [(v - mean) / std for v in values]


class CitationChainBreakDetector:
    def __init__(
        self,
        graph: DynamicGraph,
        min_chain_length: int = 3,
        severity_threshold: float = 1.5,
    ):
        self.graph = graph
        self.min_chain_length = min_chain_length
        self.severity_threshold = severity_threshold

    def _extract_chains(self, snapshot: GraphSnapshot) -> List[List[str]]:
        visited: Set[str] = set()
        chains: List[List[str]] = []

        def _dfs(node_id: str, current_chain: List[str]):
            visited.add(node_id)
            current_chain.append(node_id)
            out_nbrs = snapshot.out_neighbors(node_id)

            extended = False
            for nbr_id, _w in out_nbrs:
                if nbr_id not in visited:
                    extended = True
                    _dfs(nbr_id, current_chain)

            if not extended and len(current_chain) >= self.min_chain_length:
                chains.append(list(current_chain))

            current_chain.pop()
            visited.discard(node_id)

        for nid in snapshot.all_node_ids():
            if snapshot.in_degree(nid) == 0:
                _dfs(nid, [])

        return chains

    def detect(self, timestamp: float) -> List[ChainBreak]:
        snapshot_t = self.graph.snapshot_at(timestamp)
        snapshot_prev = None

        all_times = self.graph.time_points()
        prev_times = [t for t in all_times if t < timestamp]
        if prev_times:
            snapshot_prev = self.graph.snapshot_at(prev_times[-1])

        if snapshot_prev is None:
            return []

        chains_prev = self._extract_chains(snapshot_prev)
        breaks: List[ChainBreak] = []

        for chain in chains_prev:
            for i in range(len(chain) - 1):
                src = chain[i]
                tgt = chain[i + 1]

                src_exists = snapshot_t.get_node(src) is not None
                tgt_exists = snapshot_t.get_node(tgt) is not None

                if not src_exists or not tgt_exists:
                    continue

                edge_exists = False
                for nbr, _w in snapshot_t.out_neighbors(src):
                    if nbr == tgt:
                        edge_exists = True
                        break

                if not edge_exists:
                    prev_out_deg = snapshot_prev.out_degree(src)
                    curr_out_deg = snapshot_t.out_degree(src)

                    if prev_out_deg > 0 and curr_out_deg < prev_out_deg:
                        severity = (prev_out_deg - curr_out_deg) / prev_out_deg
                        if severity >= self.severity_threshold:
                            breaks.append(ChainBreak(
                                break_node_id=src,
                                predecessor_id=chain[i - 1] if i > 0 else "",
                                expected_successor_id=tgt,
                                break_timestamp=timestamp,
                                severity=severity,
                            ))

        return breaks


class AbnormalClosureDetector:
    def __init__(
        self,
        graph: DynamicGraph,
        max_cycle_length: int = 6,
        time_span_threshold: float = 2.0,
        anomaly_score_threshold: float = 1.5,
    ):
        self.graph = graph
        self.max_cycle_length = max_cycle_length
        self.time_span_threshold = time_span_threshold
        self.anomaly_score_threshold = anomaly_score_threshold

    def _find_cycles(self, snapshot: GraphSnapshot) -> List[List[str]]:
        cycles: List[List[str]] = []
        visited: Set[str] = set()

        def _dfs(start: str, current: str, path: List[str]):
            for nbr, _w in snapshot.out_neighbors(current):
                if nbr == start and len(path) >= 2:
                    cycles.append(path + [start])
                elif nbr not in visited and len(path) < self.max_cycle_length:
                    visited.add(nbr)
                    _dfs(start, nbr, path + [nbr])
                    visited.discard(nbr)

        for nid in snapshot.all_node_ids():
            visited.add(nid)
            _dfs(nid, nid, [nid])
            visited.discard(nid)

        unique_cycles: List[List[str]] = []
        seen: Set[Tuple[str, ...]] = set()
        for c in cycles:
            key = tuple(sorted(set(c[:-1])))
            if key not in seen:
                seen.add(key)
                unique_cycles.append(c)

        return unique_cycles

    def _compute_closure_anomaly_score(
        self, cycle: List[str], snapshot: GraphSnapshot
    ) -> Tuple[float, float]:
        timestamps = []
        for nid in cycle[:-1]:
            node = snapshot.get_node(nid)
            if node:
                timestamps.append(node.timestamp)

        if len(timestamps) < 2:
            return 0.0, 0.0

        time_span = max(timestamps) - min(timestamps)
        path_length = len(cycle) - 1

        if time_span == 0:
            return float("inf"), time_span

        density = path_length / time_span

        all_spans = []
        all_nodes = snapshot.all_node_ids()
        for nid in all_nodes:
            node = snapshot.get_node(nid)
            if node:
                for nbr, _w in snapshot.out_neighbors(nid):
                    nbr_node = snapshot.get_node(nbr)
                    if nbr_node:
                        span = abs(node.timestamp - nbr_node.timestamp)
                        if span > 0:
                            all_spans.append(span)

        if not all_spans:
            return 0.0, time_span

        avg_span = sum(all_spans) / len(all_spans)
        expected_density = 1.0 / avg_span if avg_span > 0 else 0

        if expected_density == 0:
            return 0.0, time_span

        score = density / expected_density

        return score, time_span

    def detect(self, timestamp: float) -> List[AbnormalClosure]:
        snapshot = self.graph.snapshot_at(timestamp)
        cycles = self._find_cycles(snapshot)
        results: List[AbnormalClosure] = []

        for cycle in cycles:
            score, time_span = self._compute_closure_anomaly_score(cycle, snapshot)

            is_anomalous = False
            if time_span > 0 and time_span < self.time_span_threshold:
                is_anomalous = True
            if score > self.anomaly_score_threshold:
                is_anomalous = True

            if is_anomalous:
                results.append(AbnormalClosure(
                    path=cycle,
                    closure_timestamp=timestamp,
                    path_length=len(cycle) - 1,
                    time_span=time_span,
                    anomaly_score=score,
                ))

        results.sort(key=lambda x: x.anomaly_score, reverse=True)
        return results


class PageRankAnomalyDetector:
    def __init__(
        self,
        graph: DynamicGraph,
        z_threshold: float = 2.0,
    ):
        self.graph = graph
        self.z_threshold = z_threshold

    def detect(
        self,
        interval: Optional[float] = None,
        time_points: Optional[List[float]] = None,
    ) -> Dict[str, List[Tuple[float, float]]]:
        from temporal_pagerank import TemporalPageRank

        tpr = TemporalPageRank(self.graph)
        series = tpr.compute_time_series(interval, time_points)

        anomalies: Dict[str, List[Tuple[float, float]]] = {}

        for nid, ts in series.items():
            if len(ts.scores) < 3:
                continue

            diffs = [
                ts.scores[i] - ts.scores[i - 1]
                for i in range(1, len(ts.scores))
            ]

            z_scores = _z_score(diffs)

            node_anomalies = []
            for i, z in enumerate(z_scores):
                if abs(z) > self.z_threshold:
                    node_anomalies.append((ts.timestamps[i + 1], z))

            if node_anomalies:
                anomalies[nid] = node_anomalies

        return anomalies


class AnomalyDetectionService:
    def __init__(self, graph: DynamicGraph):
        self.graph = graph
        self.chain_detector = CitationChainBreakDetector(graph)
        self.closure_detector = AbnormalClosureDetector(graph)
        self.pr_anomaly_detector = PageRankAnomalyDetector(graph)

    def detect_at(
        self,
        timestamp: float,
        detect_breaks: bool = True,
        detect_closures: bool = True,
        detect_pr_anomalies: bool = False,
    ) -> AnomalyReport:
        report = AnomalyReport()

        if detect_breaks:
            report.chain_breaks = self.chain_detector.detect(timestamp)

        if detect_closures:
            report.abnormal_closures = self.closure_detector.detect(timestamp)

        if detect_pr_anomalies:
            report.pagerank_anomalies = self.pr_anomaly_detector.detect()

        return report

    def detect_all_timestamps(
        self,
        interval: Optional[float] = None,
    ) -> List[Tuple[float, AnomalyReport]]:
        time_points = self.graph.time_points(interval)
        results: List[Tuple[float, AnomalyReport]] = []

        for t in time_points:
            snapshot = self.graph.snapshot_at(t)
            if snapshot.node_count() == 0:
                continue
            report = self.detect_at(t)
            if report.chain_breaks or report.abnormal_closures:
                results.append((t, report))

        return results
