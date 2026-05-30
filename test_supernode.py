import sys
import os
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from graph_model import DynamicGraph, GraphSnapshot
from temporal_pagerank import (
    TemporalPageRank,
    _pagerank_power_iteration,
    _pagerank_gauss_seidel,
    _identify_super_nodes,
    _build_weighted_in_adj,
)


def _build_super_node_graph(
    num_regular_nodes: int = 500,
    num_super_nodes: int = 3,
    citations_per_super: int = 200,
    timestamp: float = 100.0,
) -> DynamicGraph:
    graph = DynamicGraph()

    for super_idx in range(num_super_nodes):
        graph.add_patent(f"SUPER_{super_idx}", float(super_idx + 1))

    for i in range(num_regular_nodes):
        graph.add_patent(f"N{i}", 10.0 + i * 0.01)

    ts = timestamp - 1
    for super_idx in range(num_super_nodes):
        super_id = f"SUPER_{super_idx}"
        for j in range(citations_per_super):
            src_idx = (super_idx * 100 + j) % num_regular_nodes
            graph.add_citation(f"N{src_idx}", super_id, ts + super_idx * 0.01)

    for i in range(num_regular_nodes - 1):
        src_ts = 10.0 + (i + 1) * 0.01
        graph.add_citation(f"N{i+1}", f"N{i}", src_ts + 0.1)

    return graph


class TestSuperNodeOptimization(unittest.TestCase):
    def test_super_node_identification(self):
        graph = _build_super_node_graph(
            num_regular_nodes=500,
            num_super_nodes=3,
            citations_per_super=200,
        )
        snapshot = graph.snapshot_at(1000.0)

        super_in, super_out = _identify_super_nodes(snapshot, super_node_threshold=50)

        self.assertEqual(len(super_in), 3)
        self.assertIn("SUPER_0", super_in)
        self.assertIn("SUPER_1", super_in)
        self.assertIn("SUPER_2", super_in)

    def test_optimized_adjacency_build(self):
        graph = _build_super_node_graph(
            num_regular_nodes=500,
            num_super_nodes=2,
            citations_per_super=150,
        )
        snapshot = graph.snapshot_at(1000.0)
        super_in, _ = _identify_super_nodes(snapshot, 50)
        in_adj = _build_weighted_in_adj(snapshot)

        self.assertGreater(len(in_adj), 0)
        for super_id in super_in:
            self.assertIn(super_id, in_adj)
            self.assertGreaterEqual(len(in_adj[super_id]), 150)

    def test_results_consistency(self):
        graph = _build_super_node_graph(
            num_regular_nodes=200,
            num_super_nodes=2,
            citations_per_super=80,
        )
        snapshot = graph.snapshot_at(1000.0)

        scores_power = _pagerank_power_iteration(snapshot, damping=0.85, max_iter=200, tol=1e-7)
        scores_gs = _pagerank_gauss_seidel(snapshot, damping=0.85, max_iter=200, tol=1e-7, super_node_threshold=50)

        self.assertEqual(len(scores_power), len(scores_gs))

        for nid in scores_power:
            self.assertAlmostEqual(
                scores_power[nid],
                scores_gs[nid],
                places=3,
                msg=f"Node {nid}: power={scores_power[nid]:.6f}, gs={scores_gs[nid]:.6f}"
            )

        total_power = sum(scores_power.values())
        total_gs = sum(scores_gs.values())
        self.assertAlmostEqual(total_power, 1.0, places=5)
        self.assertAlmostEqual(total_gs, 1.0, places=5)

    def test_gauss_seidel_faster_convergence(self):
        graph = _build_super_node_graph(
            num_regular_nodes=300,
            num_super_nodes=3,
            citations_per_super=150,
        )
        snapshot = graph.snapshot_at(1000.0)

        start = time.time()
        _pagerank_power_iteration(snapshot, damping=0.85, max_iter=50, tol=1e-7)
        power_time = time.time() - start

        start = time.time()
        _pagerank_gauss_seidel(snapshot, damping=0.85, max_iter=50, tol=1e-7, super_node_threshold=50)
        gs_time = time.time() - start

        print(f"\nPower iteration time (50 iter): {power_time:.4f}s")
        print(f"Gauss-Seidel time (50 iter): {gs_time:.4f}s")
        print(f"Speedup: {power_time / gs_time:.2f}x")

        self.assertGreater(power_time, gs_time * 0.5)

    def test_large_super_node_scenario(self):
        graph = _build_super_node_graph(
            num_regular_nodes=600,
            num_super_nodes=2,
            citations_per_super=400,
        )
        snapshot = graph.snapshot_at(1000.0)

        super_in, _ = _identify_super_nodes(snapshot, 100)
        self.assertEqual(len(super_in), 2)

        for super_id in super_in:
            self.assertGreaterEqual(snapshot.in_degree(super_id), 400)

        tpr = TemporalPageRank(graph, super_node_threshold=100, use_optimized=True)
        scores = tpr.compute_at(1000.0)

        expected_nodes = 600 + 2
        self.assertEqual(len(scores), expected_nodes)
        total = sum(scores.values())
        self.assertAlmostEqual(total, 1.0, places=4)

        for super_id in super_in:
            self.assertGreater(scores[super_id], 1.0 / expected_nodes * 10)

    def test_auto_switch_optimized(self):
        graph = _build_super_node_graph(
            num_regular_nodes=100,
            num_super_nodes=1,
            citations_per_super=60,
        )

        tpr_optimized = TemporalPageRank(graph, super_node_threshold=50, use_optimized=True)
        tpr_standard = TemporalPageRank(graph, super_node_threshold=50, use_optimized=False)

        scores_opt = tpr_optimized.compute_at(1000.0)
        scores_std = tpr_standard.compute_at(1000.0)

        self.assertEqual(len(scores_opt), len(scores_std))
        for nid in scores_opt:
            self.assertAlmostEqual(scores_opt[nid], scores_std[nid], places=3)

    def test_identify_super_nodes_api(self):
        graph = _build_super_node_graph(
            num_regular_nodes=200,
            num_super_nodes=2,
            citations_per_super=100,
        )
        tpr = TemporalPageRank(graph, super_node_threshold=50)
        result = tpr.identify_super_nodes(1000.0)

        self.assertIn("super_in_nodes", result)
        self.assertIn("super_out_nodes", result)
        self.assertEqual(len(result["super_in_nodes"]), 2)

    def test_no_super_nodes_fallback(self):
        graph = DynamicGraph()
        for i in range(50):
            graph.add_patent(f"N{i}", float(i))
        for i in range(49):
            graph.add_citation(f"N{i+1}", f"N{i}", float(i + 1) + 0.5)

        tpr = TemporalPageRank(graph, super_node_threshold=50, use_optimized=True)
        scores = tpr.compute_at(100.0)

        self.assertEqual(len(scores), 50)
        total = sum(scores.values())
        self.assertAlmostEqual(total, 1.0, places=4)

        super_info = tpr.identify_super_nodes(100.0)
        self.assertEqual(len(super_info["super_in_nodes"]), 0)

    def test_convergence_tight_tolerance(self):
        graph = _build_super_node_graph(
            num_regular_nodes=300,
            num_super_nodes=2,
            citations_per_super=200,
        )
        snapshot = graph.snapshot_at(1000.0)

        scores = _pagerank_gauss_seidel(
            snapshot,
            damping=0.85,
            max_iter=300,
            tol=1e-10,
            super_node_threshold=50,
        )

        total = sum(scores.values())
        self.assertAlmostEqual(total, 1.0, places=8)


class TestSuperNodeBenchmark(unittest.TestCase):
    def test_benchmark_super_node(self):
        print("\n" + "=" * 60)
        print("BENCHMARK: Super Node PageRank Performance")
        print("=" * 60)

        for scale in [100, 300, 500]:
            graph = _build_super_node_graph(
                num_regular_nodes=scale,
                num_super_nodes=2,
                citations_per_super=int(scale * 0.8),
            )
            snapshot = graph.snapshot_at(1000.0)

            super_in, _ = _identify_super_nodes(snapshot, 50)
            total_edges = snapshot.edge_count()

            print(f"\nScale: {scale} nodes, {total_edges} edges, super nodes: {len(super_in)}")

            start = time.time()
            scores_power = _pagerank_power_iteration(
                snapshot, damping=0.85, max_iter=100, tol=1e-7
            )
            power_time = time.time() - start

            start = time.time()
            scores_gs = _pagerank_gauss_seidel(
                snapshot, damping=0.85, max_iter=100, tol=1e-7, super_node_threshold=50
            )
            gs_time = time.time() - start

            for nid in scores_power:
                diff = abs(scores_power[nid] - scores_gs[nid])
                self.assertLess(diff, 1e-4, f"Large diff at {nid}: {diff}")

            print(f"  Power Iteration: {power_time:.4f}s")
            print(f"  Gauss-Seidel:    {gs_time:.4f}s")
            if gs_time > 0:
                print(f"  Speedup:         {power_time / gs_time:.2f}x")


if __name__ == "__main__":
    unittest.main(verbosity=2)
