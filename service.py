from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from graph_model import DynamicGraph, GraphSnapshot, PatentNode, CitationEdge
from temporal_pagerank import TemporalPageRank, PageRankTimeSeries
from anomaly_detector import AnomalyDetectionService, AnomalyReport
from community_detection import (
    LouvainCommunityDetector,
    ForceDirectedLayout,
    CommunityEvolutionTracker,
    CommunitySnapshot,
)


@dataclass
class PatentInput:
    patent_id: str
    timestamp: float
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class CitationInput:
    source_id: str
    target_id: str
    timestamp: float
    weight: float = 1.0


class PatentAnalysisService:
    def __init__(self):
        self.graph = DynamicGraph()
        self._tpr: Optional[TemporalPageRank] = None
        self._anomaly_service: Optional[AnomalyDetectionService] = None
        self._community_cache: Dict[str, Any] = {}

    def _ensure_tpr(self) -> TemporalPageRank:
        if self._tpr is None:
            self._tpr = TemporalPageRank(self.graph)
        return self._tpr

    def _ensure_anomaly(self) -> AnomalyDetectionService:
        if self._anomaly_service is None:
            self._anomaly_service = AnomalyDetectionService(self.graph)
        return self._anomaly_service

    def _get_cache_key(self, prefix: str, **kwargs) -> str:
        key_parts = [prefix]
        for k, v in sorted(kwargs.items()):
            key_parts.append(f"{k}={v}")
        return "_".join(key_parts)

    def load_patents(self, patents: List[PatentInput]) -> int:
        count = 0
        for p in patents:
            self.graph.add_patent(p.patent_id, p.timestamp, p.metadata or {})
            count += 1
        self._invalidate()
        return count

    def load_citations(self, citations: List[CitationInput]) -> int:
        count = 0
        for c in citations:
            self.graph.add_citation(c.source_id, c.target_id, c.timestamp, c.weight)
            count += 1
        self._invalidate()
        return count

    def _invalidate(self):
        self._tpr = None
        self._anomaly_service = None

    def get_snapshot(self, timestamp: float) -> Dict[str, Any]:
        snapshot = self.graph.snapshot_at(timestamp)
        return {
            "timestamp": timestamp,
            "node_count": snapshot.node_count(),
            "edge_count": snapshot.edge_count(),
            "nodes": snapshot.all_node_ids(),
        }

    def get_pagerank(
        self,
        timestamp: float,
        damping: float = 0.85,
    ) -> Dict[str, float]:
        tpr = self._ensure_tpr()
        return tpr.compute_at(timestamp)

    def get_pagerank_timeseries(
        self,
        interval: Optional[float] = None,
        time_points: Optional[List[float]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        tpr = self._ensure_tpr()
        series = tpr.compute_time_series(interval, time_points)
        result: Dict[str, Dict[str, Any]] = {}
        for nid, ts in series.items():
            result[nid] = {
                "timestamps": ts.timestamps,
                "scores": ts.scores,
            }
        return result

    def get_pagerank_ranking(self, timestamp: float, k: int = 10) -> List[Dict[str, Any]]:
        tpr = self._ensure_tpr()
        top_k = tpr.top_k_at(timestamp, k)
        return [{"patent_id": nid, "score": score} for nid, score in top_k]

    def get_pagerank_volatility(
        self,
        interval: Optional[float] = None,
        time_points: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        tpr = self._ensure_tpr()
        return tpr.volatility(interval, time_points)

    def identify_super_nodes(
        self,
        timestamp: float,
    ) -> Dict[str, List[str]]:
        tpr = self._ensure_tpr()
        return tpr.identify_super_nodes(timestamp)

    def set_pagerank_config(
        self,
        damping: Optional[float] = None,
        max_iter: Optional[int] = None,
        tol: Optional[float] = None,
        super_node_threshold: Optional[int] = None,
        use_optimized: Optional[bool] = None,
    ):
        tpr = self._ensure_tpr()
        if damping is not None:
            tpr.damping = damping
        if max_iter is not None:
            tpr.max_iter = max_iter
        if tol is not None:
            tpr.tol = tol
        if super_node_threshold is not None:
            tpr.super_node_threshold = super_node_threshold
        if use_optimized is not None:
            tpr.use_optimized = use_optimized
        self._results = {}

    def detect_anomalies(
        self,
        timestamp: float,
        detect_breaks: bool = True,
        detect_closures: bool = True,
        detect_pr_anomalies: bool = False,
    ) -> Dict[str, Any]:
        anomaly_svc = self._ensure_anomaly()
        report = anomaly_svc.detect_at(
            timestamp, detect_breaks, detect_closures, detect_pr_anomalies
        )
        return self._serialize_report(report)

    def detect_anomalies_all(
        self,
        interval: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        anomaly_svc = self._ensure_anomaly()
        results = anomaly_svc.detect_all_timestamps(interval)
        output = []
        for t, report in results:
            serialized = self._serialize_report(report)
            serialized["timestamp"] = t
            output.append(serialized)
        return output

    def full_analysis(
        self,
        interval: Optional[float] = None,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        time_points = self.graph.time_points(interval)
        if not time_points:
            return {"error": "No time points available"}

        latest_t = time_points[-1]
        snapshot = self.graph.snapshot_at(latest_t)

        tpr = self._ensure_tpr()
        anomaly_svc = self._ensure_anomaly()

        pr_scores = tpr.compute_at(latest_t)
        top_ranked = tpr.top_k_at(latest_t, top_k)
        volatility = tpr.volatility(interval, time_points)

        anomaly_report = anomaly_svc.detect_at(latest_t)

        pr_series = tpr.compute_time_series(interval, time_points)

        node_details = []
        for nid, score in sorted(pr_scores.items(), key=lambda x: x[1], reverse=True):
            ts = pr_series.get(nid)
            node_details.append({
                "patent_id": nid,
                "pagerank": score,
                "volatility": volatility.get(nid, 0.0),
                "in_degree": snapshot.in_degree(nid),
                "out_degree": snapshot.out_degree(nid),
                "time_series_available": ts is not None and len(ts.scores) > 1,
            })

        return {
            "summary": {
                "total_patents": self.graph.node_count(),
                "total_citations": self.graph.edge_count(),
                "time_range": [time_points[0], time_points[-1]] if time_points else [],
                "analysis_timestamp": latest_t,
            },
            "top_ranked": [
                {"patent_id": nid, "score": score} for nid, score in top_ranked
            ],
            "anomalies": self._serialize_report(anomaly_report),
            "node_details": node_details,
        }

    def _serialize_report(self, report: AnomalyReport) -> Dict[str, Any]:
        breaks = [
            {
                "break_node": b.break_node_id,
                "predecessor": b.predecessor_id,
                "expected_successor": b.expected_successor_id,
                "timestamp": b.break_timestamp,
                "severity": b.severity,
            }
            for b in report.chain_breaks
        ]

        closures = [
            {
                "path": c.path,
                "timestamp": c.closure_timestamp,
                "path_length": c.path_length,
                "time_span": c.time_span,
                "anomaly_score": c.anomaly_score,
            }
            for c in report.abnormal_closures
        ]

        pr_anomalies = {
            nid: [(t, z) for t, z in entries]
            for nid, entries in report.pagerank_anomalies.items()
        }

        return {
            "chain_breaks": breaks,
            "abnormal_closures": closures,
            "pagerank_anomalies": pr_anomalies,
        }

    def detect_communities(
        self,
        timestamp: float,
        resolution: float = 1.0,
    ) -> Dict[str, Any]:
        snapshot = self.graph.snapshot_at(timestamp)
        detector = LouvainCommunityDetector(resolution=resolution)
        node_to_comm, modularity = detector.detect(snapshot)

        communities: Dict[str, List[str]] = {}
        for node, comm in node_to_comm.items():
            if comm not in communities:
                communities[comm] = []
            communities[comm].append(node)

        return {
            "timestamp": timestamp,
            "modularity": modularity,
            "node_to_community": node_to_comm,
            "communities": communities,
        }

    def _compute_community_positions(
        self,
        snapshot: GraphSnapshot,
        node_to_comm: Dict[str, str],
        prev_positions: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Dict[str, Tuple[float, float]]:
        layout = ForceDirectedLayout(iterations=80, k_factor=5.0)
        node_positions = layout.layout(snapshot, node_to_comm, prev_positions)

        comm_centers: Dict[str, Tuple[float, float]] = {}
        comm_sizes: Dict[str, int] = {}

        for node, comm in node_to_comm.items():
            if node in node_positions:
                if comm not in comm_centers:
                    comm_centers[comm] = (0.0, 0.0)
                    comm_sizes[comm] = 0
                x, y = node_positions[node]
                cx, cy = comm_centers[comm]
                comm_centers[comm] = (cx + x, cy + y)
                comm_sizes[comm] += 1

        for comm in comm_centers:
            cx, cy = comm_centers[comm]
            size = comm_sizes[comm]
            comm_centers[comm] = (cx / size, cy / size)

        return comm_centers

    def community_evolution(
        self,
        interval: Optional[float] = None,
        resolution: float = 1.0,
    ) -> Dict[str, Any]:
        cache_key = self._get_cache_key(
            "comm_evo",
            interval=interval,
            resolution=resolution,
        )
        if cache_key in self._community_cache:
            return self._community_cache[cache_key]

        time_points = self.graph.time_points(interval)
        if not time_points:
            return {"error": "No time points available"}

        detector = LouvainCommunityDetector(resolution=resolution)
        tracker = CommunityEvolutionTracker(match_threshold=0.5)

        detections = []
        modularities = []

        for t in time_points:
            snapshot = self.graph.snapshot_at(t)
            if snapshot.node_count() < 3:
                continue
            node_to_comm, Q = detector.detect(snapshot)
            detections.append((t, node_to_comm))
            modularities.append((t, Q))

        if not detections:
            return {"error": "Insufficient data for community detection"}

        snapshots = tracker.track_evolution(detections)

        tpr = self._ensure_tpr()
        prev_comm_positions: Optional[Dict[str, Tuple[float, float]]] = None

        result_snapshots = []

        for i, snap in enumerate(snapshots):
            t = snap.timestamp
            graph_snapshot = self.graph.snapshot_at(t)
            pr_scores = tpr.compute_at(t)

            comm_positions = self._compute_community_positions(
                graph_snapshot, snap.node_to_community, prev_comm_positions
            )

            if prev_comm_positions:
                for comm in comm_positions:
                    if comm in prev_comm_positions:
                        px, py = prev_comm_positions[comm]
                        cx, cy = comm_positions[comm]
                        comm_positions[comm] = (px * 0.3 + cx * 0.7, py * 0.3 + cy * 0.7)

            prev_comm_positions = comm_positions

            comm_list = []
            for comm in snap.communities:
                comm_id = comm.id
                nodes_list = list(comm.nodes)
                node_pr = [(n, pr_scores.get(n, 0.0)) for n in nodes_list]
                node_pr.sort(key=lambda x: x[1], reverse=True)
                top_nodes = node_pr[:10]

                pos = comm_positions.get(comm_id, (0.5, 0.5))

                comm_list.append(
                    {
                        "id": comm_id,
                        "name": f"社区 {comm_id}",
                        "size": len(nodes_list),
                        "color": comm.color,
                        "position": {"x": pos[0], "y": pos[1]},
                        "core_nodes": [
                            {"id": n, "pagerank": pr} for n, pr in top_nodes
                        ],
                    }
                )

            result_snapshots.append(
                {
                    "timestamp": t,
                    "modularity": modularities[i][1] if i < len(modularities) else 0,
                    "communities": comm_list,
                }
            )

        result = {
            "timestamps": [s["timestamp"] for s in result_snapshots],
            "modularity_series": modularities,
            "snapshots": result_snapshots,
        }

        self._community_cache[cache_key] = result
        return result

    def clear_cache(self):
        self._community_cache = {}
        self._invalidate()
