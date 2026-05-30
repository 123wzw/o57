from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from graph_model import DynamicGraph, GraphSnapshot


def _identify_super_nodes(
    snapshot: GraphSnapshot,
    super_node_threshold: int = 50,
) -> Tuple[Set[str], Set[str]]:
    super_in: Set[str] = set()
    super_out: Set[str] = set()
    for nid in snapshot.all_node_ids():
        if snapshot.in_degree(nid) >= super_node_threshold:
            super_in.add(nid)
        if snapshot.out_degree(nid) >= super_node_threshold:
            super_out.add(nid)
    return super_in, super_out


def _build_weighted_in_adj(
    snapshot: GraphSnapshot,
) -> Dict[str, List[Tuple[str, float]]]:
    in_adj: Dict[str, List[Tuple[str, float]]] = defaultdict(list)

    for src in snapshot.all_node_ids():
        out_neighbors = snapshot.out_neighbors(src)
        if not out_neighbors:
            continue

        src_out_deg = len(out_neighbors)
        weight_per_nbr = 1.0 / src_out_deg

        for tgt, _w in out_neighbors:
            in_adj[tgt].append((src, weight_per_nbr))

    return dict(in_adj)


def _pagerank_gauss_seidel(
    snapshot: GraphSnapshot,
    damping: float = 0.85,
    max_iter: int = 500,
    tol: float = 1e-8,
    super_node_threshold: int = 50,
) -> Dict[str, float]:
    nodes = snapshot.all_node_ids()
    n = len(nodes)
    if n == 0:
        return {}

    rank: Dict[str, float] = {nid: 1.0 / n for nid in nodes}
    out_deg: Dict[str, int] = {nid: snapshot.out_degree(nid) for nid in nodes}

    super_in_nodes, _ = _identify_super_nodes(snapshot, super_node_threshold)
    in_adj = _build_weighted_in_adj(snapshot)

    dangling_nodes = [nid for nid in nodes if out_deg[nid] == 0]
    tele_prob = (1 - damping) / n

    regular_nodes = [nid for nid in nodes if nid not in super_in_nodes]

    def _compute_node_score(nid: str, dangling_sum: float) -> float:
        s = 0.0
        for src, w in in_adj.get(nid, []):
            s += rank[src] * w
        return tele_prob + damping * (s + dangling_sum / n)

    prev_residual = float("inf")
    stagnant_count = 0

    for iter_num in range(max_iter):
        dangling_sum = sum(rank[nid] for nid in dangling_nodes)

        total_residual = 0.0
        super_residuals: List[Tuple[float, str]] = []

        for nid in regular_nodes:
            old_val = rank[nid]
            new_val = _compute_node_score(nid, dangling_sum)
            residual = abs(new_val - old_val)
            rank[nid] = new_val
            total_residual += residual

        for nid in super_in_nodes:
            old_val = rank[nid]
            new_val = _compute_node_score(nid, dangling_sum)
            residual = abs(new_val - old_val)
            super_residuals.append((-residual, nid))

        super_residuals.sort()
        for neg_res, nid in super_residuals:
            old_val = rank[nid]
            new_val = _compute_node_score(nid, dangling_sum)
            residual = abs(new_val - old_val)
            rank[nid] = new_val
            total_residual += residual

        if total_residual < tol * n:
            break

        if total_residual >= prev_residual:
            stagnant_count += 1
            if stagnant_count > 10:
                break
        else:
            stagnant_count = 0

        prev_residual = total_residual

    total = sum(rank.values())
    if abs(total - 1.0) > 1e-12 and total > 0:
        for nid in rank:
            rank[nid] /= total

    return rank


def _pagerank_power_iteration(
    snapshot: GraphSnapshot,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Dict[str, float]:
    nodes = snapshot.all_node_ids()
    n = len(nodes)
    if n == 0:
        return {}

    rank: Dict[str, float] = {nid: 1.0 / n for nid in nodes}
    out_deg: Dict[str, int] = {nid: snapshot.out_degree(nid) for nid in nodes}

    dangling_sum = sum(rank[nid] for nid in nodes if out_deg[nid] == 0)

    for _ in range(max_iter):
        new_rank: Dict[str, float] = {}
        for nid in nodes:
            s = 0.0
            for src, _w in snapshot.in_neighbors(nid):
                if out_deg[src] > 0:
                    s += rank[src] / out_deg[src]
            new_rank[nid] = (1 - damping) / n + damping * (s + dangling_sum / n)

        dangling_sum = sum(new_rank[nid] for nid in nodes if out_deg[nid] == 0)

        delta = sum(abs(new_rank[nid] - rank[nid]) for nid in nodes)
        rank = new_rank
        if delta < tol:
            break

    return rank


@dataclass
class PageRankTimeSeries:
    node_id: str
    timestamps: List[float]
    scores: List[float]


class TemporalPageRank:
    def __init__(
        self,
        graph: DynamicGraph,
        damping: float = 0.85,
        max_iter: int = 500,
        tol: float = 1e-8,
        super_node_threshold: int = 50,
        use_optimized: bool = True,
    ):
        self.graph = graph
        self.damping = damping
        self.max_iter = max_iter
        self.tol = tol
        self.super_node_threshold = super_node_threshold
        self.use_optimized = use_optimized
        self._results: Dict[float, Dict[str, float]] = {}

    def _compute_pagerank(self, snapshot: GraphSnapshot) -> Dict[str, float]:
        if self.use_optimized:
            super_in, super_out = _identify_super_nodes(snapshot, self.super_node_threshold)
            if super_in or super_out:
                return _pagerank_gauss_seidel(
                    snapshot,
                    damping=self.damping,
                    max_iter=self.max_iter,
                    tol=self.tol,
                    super_node_threshold=self.super_node_threshold,
                )
        return _pagerank_power_iteration(
            snapshot,
            damping=self.damping,
            max_iter=self.max_iter,
            tol=self.tol * 10,
        )

    def compute_at(self, timestamp: float) -> Dict[str, float]:
        if timestamp in self._results:
            return self._results[timestamp]
        snapshot = self.graph.snapshot_at(timestamp)
        result = self._compute_pagerank(snapshot)
        self._results[timestamp] = result
        return result

    def compute_time_series(
        self,
        interval: Optional[float] = None,
        time_points: Optional[List[float]] = None,
    ) -> Dict[str, PageRankTimeSeries]:
        if time_points is None:
            time_points = self.graph.time_points(interval)

        all_scores: Dict[str, List[float]] = defaultdict(list)
        all_nodes_per_time: Dict[float, set] = {}
        actual_times: List[float] = []

        for t in time_points:
            snapshot = self.graph.snapshot_at(t)
            if snapshot.node_count() == 0:
                continue
            scores = self.compute_at(t)
            actual_times.append(t)
            all_nodes_per_time[t] = set(scores.keys())
            for nid, score in scores.items():
                all_scores[nid].append(score)

        result: Dict[str, PageRankTimeSeries] = {}
        for nid in all_scores:
            node_times = []
            node_scores = []
            score_idx = 0
            for t in actual_times:
                if nid in all_nodes_per_time.get(t, set()):
                    if score_idx < len(all_scores[nid]):
                        node_times.append(t)
                        node_scores.append(all_scores[nid][score_idx])
                        score_idx += 1
            result[nid] = PageRankTimeSeries(
                node_id=nid, timestamps=node_times, scores=node_scores
            )

        return result

    def rank_change(
        self,
        t1: float,
        t2: float,
    ) -> Dict[str, float]:
        scores_t1 = self.compute_at(t1)
        scores_t2 = self.compute_at(t2)

        all_nodes = set(scores_t1.keys()) | set(scores_t2.keys())
        changes: Dict[str, float] = {}
        for nid in all_nodes:
            s1 = scores_t1.get(nid, 0.0)
            s2 = scores_t2.get(nid, 0.0)
            changes[nid] = s2 - s1
        return changes

    def top_k_at(self, timestamp: float, k: int = 10) -> List[Tuple[str, float]]:
        scores = self.compute_at(timestamp)
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_scores[:k]

    def volatility(
        self,
        interval: Optional[float] = None,
        time_points: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        series = self.compute_time_series(interval, time_points)
        result: Dict[str, float] = {}
        for nid, ts in series.items():
            if len(ts.scores) < 2:
                result[nid] = 0.0
                continue
            diffs = [
                abs(ts.scores[i] - ts.scores[i - 1])
                for i in range(1, len(ts.scores))
            ]
            result[nid] = sum(diffs) / len(diffs)
        return result

    def identify_super_nodes(self, timestamp: float) -> Dict[str, List[str]]:
        snapshot = self.graph.snapshot_at(timestamp)
        super_in, super_out = _identify_super_nodes(snapshot, self.super_node_threshold)
        return {
            "super_in_nodes": sorted(list(super_in)),
            "super_out_nodes": sorted(list(super_out)),
        }
