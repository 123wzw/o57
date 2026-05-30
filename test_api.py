import urllib.request
import json
import time
import sys

def test_api():
    print("=" * 60)
    print("社区演化分析 API 测试")
    print("=" * 60)

    base_url = "http://127.0.0.1:8080"

    print("\n[1/3] Testing /api/stats ...")
    try:
        response = urllib.request.urlopen(f"{base_url}/api/stats", timeout=10)
        data = json.loads(response.read().decode())
        print("  ✓ Success")
        print(f"    专利数量:", data["data"]["total_patents"])
        print(f"    引用数量:", data["data"]["total_citations"])
    except Exception as e:
        print(f"  ✗ Error:", e)
        return False

    print("\n[2/3] Testing /api/community/single ...")
    try:
        start = time.time()
        response = urllib.request.urlopen(
            f"{base_url}/api/community/single?timestamp=20&resolution=1.0", 
            timeout=30
        )
        elapsed = time.time() - start
        data = json.loads(response.read().decode())
        print("  ✓ Success")
        print(f"    模块度: {data['data']['modularity']:.4f}")
        print(f"    社区数量: {len(data['data']['communities'])}")
        print(f"    耗时: {elapsed:.2f}s")
    except Exception as e:
        print(f"  ✗ Error:", e)
        import traceback
        traceback.print_exc()
        return False

    print("\n[3/3] Testing /api/community/evolution ...")
    try:
        start = time.time()
        response = urllib.request.urlopen(
            f"{base_url}/api/community/evolution?interval=3&resolution=0.8", 
            timeout=60
        )
        elapsed = time.time() - start
        data = json.loads(response.read().decode())
        print("  ✓ Success")
        print(f"    时间点数量: {len(data['data']['timestamps'])}")
        print(f"    模块度范围: {data['data']['modularity_series'][0][1]:.4f} ~ {data['data']['modularity_series'][-1][1]:.4f}")
        print(f"    总耗时: {elapsed:.2f}s")
    except Exception as e:
        print(f"  ✗ Error:", e)
        import traceback
        traceback.print_exc()
        return False

    print("\n" + "=" * 60)
    print("所有测试通过！")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = test_api()
    sys.exit(0 if success else 1)
