import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from graph_model import DynamicGraph, GraphSnapshot, PatentNode, CitationEdge
from temporal_pagerank import TemporalPageRank, _pagerank_power_iteration
from anomaly_detector import (
    AnomalyDetectionService,
    CitationChainBreakDetector,
    AbnormalClosureDetector,
    PageRankAnomalyDetector,
)
from service import PatentAnalysisService, PatentInput, CitationInput


def _build_sample_graph() -> DynamicGraph:
    graph = DynamicGraph()

    patents = [
        ("P001", 1.0, {"title": "基础专利A"}),
        ("P002", 2.0, {"title": "改进专利B"}),
        ("P003", 3.0, {"title": "应用专利C"}),
        ("P004", 4.0, {"title": "延伸专利D"}),
        ("P005", 5.0, {"title": "独立专利E"}),
        ("P006", 6.0, {"title": "分支专利F"}),
        ("P007", 7.0, {"title": "汇聚专利G"}),
    ]

    for pid, ts, meta in patents:
        graph.add_patent(pid, ts, meta)

    citations = [
        ("P002", "P001", 2.5),
        ("P003", "P002", 3.5),
        ("P004", "P003", 4.5),
        ("P006", "P003", 6.5),
        ("P007", "P004", 7.5),
        ("P007", "P006", 7.5),
        ("P005", "P001", 5.5),
    ]

    for src, tgt, ts in citations:
        graph.add_citation(src, tgt, ts)

    return graph


class TestGraphModel(unittest.TestCase):
    def setUp(self):
        self.graph = _build_sample_graph()

    def test_add_patent(self):
        self.assertEqual(self.graph.node_count(), 7)
        node = self.graph.get_node("P001")
        self.assertIsNotNone(node)
        self.assertEqual(node.timestamp, 1.0)

    def test_add_citation(self):
        self.assertEqual(self.graph.edge_count(), 7)

    def test_duplicate_patent_ignored(self):
        self.graph.add_patent("P001", 10.0)
        self.assertEqual(self.graph.node_count(), 7)
        node = self.graph.get_node("P001")
        self.assertEqual(node.timestamp, 1.0)

    def test_invalid_citation_raises(self):
        with self.assertRaises(ValueError):
            self.graph.add_citation("P001", "P999", 2.0)

    def test_snapshot_at(self):
        snapshot = self.graph.snapshot_at(3.0)
        self.assertEqual(snapshot.node_count(), 3)
        self.assertGreaterEqual(snapshot.edge_count(), 1)

    def test_snapshot_at_latest(self):
        snapshot = self.graph.snapshot_at(100.0)
        self.assertEqual(snapshot.node_count(), 7)
        self.assertEqual(snapshot.edge_count(), 7)

    def test_snapshot_range(self):
        snapshot = self.graph.snapshot_range(3.0, 6.0)
        node_ids = set(snapshot.all_node_ids())
        self.assertIn("P003", node_ids)
        self.assertIn("P004", node_ids)
        self.assertIn("P005", node_ids)
        self.assertNotIn("P001", node_ids)

    def test_time_points(self):
        points = self.graph.time_points()
        self.assertGreater(len(points), 0)
        self.assertEqual(points, sorted(points))

    def test_time_points_with_interval(self):
        points = self.graph.time_points(interval=2.0)
        self.assertGreater(len(points), 0)
        for i in range(1, len(points)):
            self.assertAlmostEqual(points[i] - points[i - 1], 2.0, places=5)

    def test_snapshot_out_in_degree(self):
        snapshot = self.graph.snapshot_at(100.0)
        self.assertEqual(snapshot.in_degree("P001"), 2)
        self.assertEqual(snapshot.in_degree("P007"), 0)
        self.assertEqual(snapshot.out_degree("P007"), 2)
        self.assertEqual(snapshot.out_degree("P001"), 0)


class TestTemporalPageRank(unittest.TestCase):
    def setUp(self):
        self.graph = _build_sample_graph()
        self.tpr = TemporalPageRank(self.graph)

    def test_compute_at_early(self):
        snapshot = self.graph.snapshot_at(2.0)
        if snapshot.node_count() == 0:
            return
        scores = self.tpr.compute_at(2.0)
        total = sum(scores.values())
        self.assertAlmostEqual(total, 1.0, places=4)

    def test_compute_at_latest(self):
        scores = self.tpr.compute_at(100.0)
        self.assertEqual(len(scores), 7)
        total = sum(scores.values())
        self.assertAlmostEqual(total, 1.0, places=4)

    def test_pagerank_consistency(self):
        scores = self.tpr.compute_at(100.0)
        oldest = self.graph.get_node("P001")
        self.assertIsNotNone(oldest)
        self.assertIn("P001", scores)

    def test_top_k(self):
        top = self.tpr.top_k_at(100.0, k=3)
        self.assertEqual(len(top), 3)
        self.assertGreaterEqual(top[0][1], top[1][1])
        self.assertGreaterEqual(top[1][1], top[2][1])

    def test_rank_change(self):
        changes = self.tpr.rank_change(3.0, 100.0)
        self.assertGreater(len(changes), 0)

    def test_volatility(self):
        vol = self.tpr.volatility()
        self.assertGreater(len(vol), 0)
        for nid, v in vol.items():
            self.assertGreaterEqual(v, 0.0)

    def test_compute_time_series(self):
        series = self.tpr.compute_time_series()
        self.assertGreater(len(series), 0)
        for nid, ts in series.items():
            self.assertEqual(nid, ts.node_id)
            self.assertEqual(len(ts.timestamps), len(ts.scores))

    def test_dangling_nodes_handled(self):
        small_graph = DynamicGraph()
        small_graph.add_patent("A", 1.0)
        small_graph.add_patent("B", 2.0)
        small_graph.add_citation("A", "B", 2.5)

        tpr = TemporalPageRank(small_graph)
        scores = tpr.compute_at(10.0)
        total = sum(scores.values())
        self.assertAlmostEqual(total, 1.0, places=4)


class TestAnomalyDetector(unittest.TestCase):
    def setUp(self):
        self.graph = _build_sample_graph()

    def test_chain_break_detector_no_breaks(self):
        detector = CitationChainBreakDetector(self.graph, severity_threshold=2.0)
        breaks = detector.detect(100.0)
        self.assertIsInstance(breaks, list)

    def test_chain_break_detector_with_break(self):
        graph = DynamicGraph()
        for pid, ts in [("A", 1.0), ("B", 2.0), ("C", 3.0), ("D", 4.0)]:
            graph.add_patent(pid, ts)

        graph.add_citation("B", "A", 2.5)
        graph.add_citation("C", "B", 3.5)
        graph.add_citation("D", "C", 4.5)

        detector = CitationChainBreakDetector(graph, severity_threshold=0.5)
        breaks = detector.detect(5.0)
        self.assertIsInstance(breaks, list)

    def test_abnormal_closure_no_cycles(self):
        detector = AbnormalClosureDetector(self.graph)
        closures = detector.detect(100.0)
        self.assertIsInstance(closures, list)

    def test_abnormal_closure_with_cycle(self):
        graph = DynamicGraph()
        for pid, ts in [("A", 1.0), ("B", 1.5), ("C", 2.0)]:
            graph.add_patent(pid, ts)

        graph.add_citation("B", "A", 2.5)
        graph.add_citation("C", "B", 2.5)
        graph.add_citation("A", "C", 2.5)

        detector = AbnormalClosureDetector(
            graph, max_cycle_length=5, time_span_threshold=10.0,
            anomaly_score_threshold=0.0
        )
        closures = detector.detect(10.0)
        self.assertGreater(len(closures), 0)
        self.assertEqual(closures[0].path_length, 3)

    def test_pagerank_anomaly_detector(self):
        detector = PageRankAnomalyDetector(self.graph, z_threshold=1.5)
        anomalies = detector.detect()
        self.assertIsInstance(anomalies, dict)

    def test_anomaly_service(self):
        service = AnomalyDetectionService(self.graph)
        report = service.detect_at(100.0)
        self.assertIsNotNone(report)
        self.assertIsInstance(report.chain_breaks, list)
        self.assertIsInstance(report.abnormal_closures, list)

    def test_anomaly_service_all_timestamps(self):
        service = AnomalyDetectionService(self.graph)
        results = service.detect_all_timestamps()
        self.assertIsInstance(results, list)


class TestPatentAnalysisService(unittest.TestCase):
    def setUp(self):
        self.service = PatentAnalysisService()

        patents = [
            PatentInput("P001", 1.0, {"title": "基础专利A"}),
            PatentInput("P002", 2.0, {"title": "改进专利B"}),
            PatentInput("P003", 3.0, {"title": "应用专利C"}),
            PatentInput("P004", 4.0, {"title": "延伸专利D"}),
            PatentInput("P005", 5.0, {"title": "独立专利E"}),
        ]
        self.service.load_patents(patents)

        citations = [
            CitationInput("P002", "P001", 2.5),
            CitationInput("P003", "P002", 3.5),
            CitationInput("P004", "P003", 4.5),
            CitationInput("P005", "P001", 5.5),
        ]
        self.service.load_citations(citations)

    def test_get_snapshot(self):
        result = self.service.get_snapshot(100.0)
        self.assertEqual(result["node_count"], 5)
        self.assertEqual(result["edge_count"], 4)

    def test_get_pagerank(self):
        scores = self.service.get_pagerank(100.0)
        self.assertEqual(len(scores), 5)
        total = sum(scores.values())
        self.assertAlmostEqual(total, 1.0, places=4)

    def test_get_pagerank_timeseries(self):
        series = self.service.get_pagerank_timeseries()
        self.assertGreater(len(series), 0)

    def test_get_pagerank_ranking(self):
        ranking = self.service.get_pagerank_ranking(100.0, k=3)
        self.assertEqual(len(ranking), 3)
        self.assertIn("patent_id", ranking[0])
        self.assertIn("score", ranking[0])

    def test_detect_anomalies(self):
        result = self.service.detect_anomalies(100.0)
        self.assertIn("chain_breaks", result)
        self.assertIn("abnormal_closures", result)

    def test_full_analysis(self):
        result = self.service.full_analysis()
        self.assertIn("summary", result)
        self.assertIn("top_ranked", result)
        self.assertIn("anomalies", result)
        self.assertIn("node_details", result)
        self.assertEqual(result["summary"]["total_patents"], 5)
        self.assertEqual(result["summary"]["total_citations"], 4)

    def test_incremental_load(self):
        new_patents = [PatentInput("P006", 6.0)]
        new_citations = [CitationInput("P006", "P004", 6.5)]
        self.service.load_patents(new_patents)
        self.service.load_citations(new_citations)

        snapshot = self.service.get_snapshot(100.0)
        self.assertEqual(snapshot["node_count"], 6)
        self.assertEqual(snapshot["edge_count"], 5)

    def test_pagerank_volatility(self):
        vol = self.service.get_pagerank_volatility()
        self.assertGreater(len(vol), 0)


class TestPageRankAlgorithm(unittest.TestCase):
    def test_single_node(self):
        graph = DynamicGraph()
        graph.add_patent("A", 1.0)
        tpr = TemporalPageRank(graph)
        scores = tpr.compute_at(10.0)
        self.assertAlmostEqual(scores["A"], 1.0, places=4)

    def test_two_nodes_one_edge(self):
        graph = DynamicGraph()
        graph.add_patent("A", 1.0)
        graph.add_patent("B", 2.0)
        graph.add_citation("A", "B", 2.5)
        tpr = TemporalPageRank(graph)
        scores = tpr.compute_at(10.0)
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=4)
        self.assertGreater(scores["B"], scores["A"])

    def test_star_topology(self):
        graph = DynamicGraph()
        for i in range(5):
            graph.add_patent(f"N{i}", float(i))
        for i in range(1, 5):
            graph.add_citation(f"N{i}", "N0", float(i) + 0.5)
        tpr = TemporalPageRank(graph)
        scores = tpr.compute_at(100.0)
        self.assertGreater(scores["N0"], scores["N1"])


if __name__ == "__main__":
    unittest.main()
