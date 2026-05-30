from __future__ import annotations

import json
import os
import random
from http.server import HTTPServer, SimpleHTTPRequestHandler
from typing import Dict, Any
from urllib.parse import urlparse, parse_qs

from service import PatentAnalysisService, PatentInput, CitationInput

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(DATA_DIR, "static")

sample_patents = [
    PatentInput("P001", 1.0, {"title": "半导体制造方法", "domain": "半导体"}),
    PatentInput("P002", 2.0, {"title": "芯片封装技术", "domain": "半导体"}),
    PatentInput("P003", 3.0, {"title": "光刻机改进", "domain": "半导体"}),
    PatentInput("P004", 4.0, {"title": "化合物半导体材料", "domain": "半导体"}),
    PatentInput("P005", 5.0, {"title": "图像传感器架构", "domain": "半导体"}),
    PatentInput("P006", 6.0, {"title": "锂电池正极材料", "domain": "新能源"}),
    PatentInput("P007", 7.0, {"title": "电池管理系统", "domain": "新能源"}),
    PatentInput("P008", 8.0, {"title": "快充电路设计", "domain": "新能源"}),
    PatentInput("P009", 9.0, {"title": "固态电解质", "domain": "新能源"}),
    PatentInput("P010", 10.0, {"title": "燃料电池催化剂", "domain": "新能源"}),
    PatentInput("P011", 11.0, {"title": "卷积神经网络架构", "domain": "AI"}),
    PatentInput("P012", 12.0, {"title": "注意力机制改进", "domain": "AI"}),
    PatentInput("P013", 13.0, {"title": "模型压缩方法", "domain": "AI"}),
    PatentInput("P014", 14.0, {"title": "强化学习算法", "domain": "AI"}),
    PatentInput("P015", 15.0, {"title": "自然语言处理模型", "domain": "AI"}),
    PatentInput("P016", 16.0, {"title": "基因测序方法", "domain": "生物科技"}),
    PatentInput("P017", 17.0, {"title": "蛋白质折叠预测", "domain": "生物科技"}),
    PatentInput("P018", 18.0, {"title": "CRISPR基因编辑", "domain": "生物科技"}),
    PatentInput("P019", 19.0, {"title": "mRNA疫苗技术", "domain": "生物科技"}),
    PatentInput("P020", 20.0, {"title": "靶向药物递送", "domain": "生物科技"}),
    PatentInput("P021", 21.0, {"title": "3D堆叠芯片", "domain": "半导体"}),
    PatentInput("P022", 22.0, {"title": "鳍式场效应管", "domain": "半导体"}),
    PatentInput("P023", 23.0, {"title": "极紫外光刻技术", "domain": "半导体"}),
    PatentInput("P024", 24.0, {"title": "硅光子芯片", "domain": "半导体"}),
    PatentInput("P025", 25.0, {"title": "存算一体架构", "domain": "半导体"}),
    PatentInput("P026", 26.0, {"title": "钠离子电池", "domain": "新能源"}),
    PatentInput("P027", 27.0, {"title": "氢燃料电池系统", "domain": "新能源"}),
    PatentInput("P028", 28.0, {"title": "超级电容器", "domain": "新能源"}),
    PatentInput("P029", 29.0, {"title": "无线充电技术", "domain": "新能源"}),
    PatentInput("P030", 30.0, {"title": "光伏电池效率提升", "domain": "新能源"}),
    PatentInput("P031", 31.0, {"title": "大语言模型训练", "domain": "AI"}),
    PatentInput("P032", 32.0, {"title": "多模态融合模型", "domain": "AI"}),
    PatentInput("P033", 33.0, {"title": "知识图谱构建", "domain": "AI"}),
    PatentInput("P034", 34.0, {"title": "自动驾驶感知系统", "domain": "AI"}),
    PatentInput("P035", 35.0, {"title": "智能推荐算法", "domain": "AI"}),
    PatentInput("P036", 36.0, {"title": "CAR-T免疫疗法", "domain": "生物科技"}),
    PatentInput("P037", 37.0, {"title": "类器官芯片技术", "domain": "生物科技"}),
    PatentInput("P038", 38.0, {"title": "合成生物学", "domain": "生物科技"}),
    PatentInput("P039", 39.0, {"title": "单细胞测序", "domain": "生物科技"}),
    PatentInput("P040", 40.0, {"title": "AI辅助药物发现", "domain": "生物科技"}),
]


def generate_sample_citations():
    random.seed(42)
    citations = []

    domain_map = {}
    for p in sample_patents:
        domain = p.metadata.get("domain", "unknown")
        if domain not in domain_map:
            domain_map[domain] = []
        domain_map[domain].append(p.patent_id)

    for p in sample_patents:
        pid = p.patent_id
        p_time = p.timestamp
        domain = p.metadata.get("domain", "unknown")

        same_domain = [x for x in domain_map.get(domain, []) if x != pid]
        for src in same_domain:
            src_patent = next((x for x in sample_patents if x.patent_id == src), None)
            if src_patent and src_patent.timestamp < p_time and random.random() < 0.4:
                citations.append(
                    CitationInput(src, pid, p_time + random.random())
                )

        other_domains = [d for d in domain_map.keys() if d != domain]
        if other_domains and random.random() < 0.15:
            cross_domain = random.choice(other_domains)
            cross_patents = domain_map.get(cross_domain, [])
            for _ in range(random.randint(1, 2)):
                if cross_patents:
                    src = random.choice(cross_patents)
                    src_patent = next(
                        (x for x in sample_patents if x.patent_id == src), None
                    )
                    if src_patent and src_patent.timestamp < p_time:
                        citations.append(
                            CitationInput(src, pid, p_time + random.random())
                        )

    return citations


sample_citations = generate_sample_citations()


class CommunityAnalysisHandler(SimpleHTTPRequestHandler):
    service: PatentAnalysisService = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=STATIC_DIR, **kwargs)

    @classmethod
    def init_service(cls):
        if cls.service is None:
            cls.service = PatentAnalysisService()
            cls.service.load_patents(sample_patents)
            cls.service.load_citations(sample_citations)

    def send_json(self, data: Dict[str, Any], status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))

    def send_error_json(self, message: str, status: int = 400):
        self.send_json({"success": False, "error": message}, status)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        try:
            if path == "/":
                self.path = "/index.html"
                return super().do_GET()

            elif path == "/api/community/evolution":
                self.init_service()
                interval = float(params.get("interval", [1.0])[0])
                resolution = float(params.get("resolution", [1.0])[0])
                result = self.service.community_evolution(
                    interval=interval, resolution=resolution
                )
                self.send_json({"success": True, "data": result})

            elif path == "/api/community/single":
                self.init_service()
                timestamp = float(params.get("timestamp", [40.0])[0])
                resolution = float(params.get("resolution", [1.0])[0])
                result = self.service.detect_communities(timestamp, resolution)
                self.send_json({"success": True, "data": result})

            elif path == "/api/full-analysis":
                self.init_service()
                interval = float(params.get("interval", [2.0])[0])
                result = self.service.full_analysis(interval=interval)
                self.send_json({"success": True, "data": result})

            elif path == "/api/stats":
                self.init_service()
                result = {
                    "total_patents": self.service.graph.node_count(),
                    "total_citations": self.service.graph.edge_count(),
                    "time_range": [
                        min(p.timestamp for p in sample_patents),
                        max(p.timestamp for p in sample_patents),
                    ],
                }
                self.send_json({"success": True, "data": result})

            else:
                return super().do_GET()

        except Exception as e:
            import traceback

            traceback.print_exc()
            self.send_error_json(str(e), 500)

    def log_message(self, format, *args):
        pass


def run_server(host: str = "127.0.0.1", port: int = 8080):
    os.makedirs(STATIC_DIR, exist_ok=True)

    server = HTTPServer((host, port), CommunityAnalysisHandler)
    print(f"=" * 60)
    print(f"专利网络社区演化分析服务")
    print(f"=" * 60)
    print(f"服务器地址: http://{host}:{port}")
    print(f"API 接口:")
    print(f"  GET /api/community/evolution  - 社区演化分析")
    print(f"  GET /api/community/single     - 单时间点社区检测")
    print(f"  GET /api/full-analysis        - 完整分析报告")
    print(f"  GET /api/stats                - 基本统计信息")
    print(f"=" * 60)
    print("按 Ctrl+C 停止服务器")
    print()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务器已停止")
        server.server_close()


if __name__ == "__main__":
    run_server()
