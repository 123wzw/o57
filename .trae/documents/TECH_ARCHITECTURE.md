# 专利网络社区结构演化分析系统 - 技术架构文档

## 1. 系统架构总览

```
┌─────────────────────────────────────────────────────────────────┐
│                    Web 前端 (index.html)                         │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────────────┐  │
│  │ 动态气泡图   │  │ 模块度曲线   │  │  控制面板/时间轴      │  │
│  │  Canvas      │  │  SVG         │  │  JavaScript           │  │
│  └──────┬───────┘  └──────┬───────┘  └───────────┬───────────┘  │
└─────────┼─────────────────┼────────────────────────┼──────────────┘
          │                 │                        │
          └─────────────────┼────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                     数据服务层                                   │
│              /static /api/community/evolution                    │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                分析核心层 (community_detection.py)               │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────────────┐  │
│  │ Louvain算法  │  │ 模块度计算   │  │  二维坐标映射         │  │
│  │  (社区划分)  │  │  (演化计算)  │  │  (力导向布局)         │  │
│  └──────┬───────┘  └──────┬───────┘  └───────────┬───────────┘  │
└─────────┼─────────────────┼────────────────────────┼──────────────┘
          │                 │                        │
          └─────────────────┼────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                  图数据模型 (graph_model.py)                     │
│              DynamicGraph / GraphSnapshot                        │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. 后端技术架构

### 2.1 模块划分

| 模块 | 文件 | 职责 |
|---|---|---|
| 社区检测核心 | `community_detection.py` | Louvain算法、模块度计算、社区演化追踪 |
| 图数据模型 | `graph_model.py` | 动态图管理、快照提取（已存在） |
| 服务入口 | `service.py` | API集成、数据转换（已存在，需扩展） |
| 服务器 | `server.py` | HTTP服务器、静态文件服务、API路由 |

### 2.2 Louvain 算法设计

#### 算法流程
```
Phase 1: 节点移动 (局部优化)
   对每个节点，尝试将其移至相邻社区
   计算模块度增益 ΔQ = Q_new - Q_old
   选择增益最大的移动，若增益>0则执行
   重复直到无增益改进

Phase 2: 社区聚合 (网络粗化)
   将每个社区合并为一个"超级节点"
   社区间边权 = 两社区间所有边权之和
   社区内边权 = 社区内部所有边权之和 × 2
   构建新的粗粒度网络

Repeat: 在粗粒度网络上重复 Phase 1+2
   直到模块度不再显著提升
```

#### 模块度公式
```
Q = (1/(2m)) × Σᵢⱼ [Aᵢⱼ - (kᵢkⱼ)/(2m)] × δ(cᵢ, cⱼ)
其中:
- Aᵢⱼ: 边权矩阵
- kᵢ: 节点i的度数
- m: 总边数
- cᵢ: 节点i所属社区
- δ: Kronecker delta函数
```

### 2.3 社区演化追踪算法

```
输入: 相邻时间窗口的社区划分 Cₜ, Cₜ₊₁

1. 计算社区重叠矩阵
   overlap(cᵢ, cⱼ) = |Cₜ[cᵢ] ∩ Cₜ₊₁[cⱼ]| / |Cₜ[cᵢ] ∪ Cₜ₊₁[cⱼ]|

2. 匹配判定
   - 若 overlap(cᵢ, cⱼ) > 0.7: 延续关系 (Continue)
   - 若 cᵢ 匹配多个 cⱼ: 分裂关系 (Split)
   - 若多个 cᵢ 匹配同一个 cⱼ: 融合关系 (Merge)
   - 若 cᵢ 无匹配: 消亡 (Death)
   - 若 cⱼ 无匹配: 诞生 (Birth)

3. 社区ID继承策略
   - 延续: 继承上一时间社区ID
   - 融合: 继承最大社区的ID
   - 分裂: 子社区生成新ID
```

### 2.4 二维坐标映射 (力导向布局)

```
算法: Fruchterman-Reingold 改进版

1. 初始化
   - 所有节点随机分布在单位正方形内
   - 温度 T = 初始温度 (控制移动步长)

2. 迭代优化 (共 N 轮)
   a. 计算排斥力 (节点间)
      F_repulse(u, v) = k² / |pos[u] - pos[v]|
      其中 k = C × √(area / |V|)

   b. 计算吸引力 (边连接)
      F_attract(u, v) = |pos[u] - pos[v]|² / k

   c. 应用力并限制位移
      pos[u] += F_total × min(T, max_displacement)
      限制在画布边界内

   d. 降温
      T *= cooling_rate (如 0.95)

3. 时间平滑
   - 相邻时间窗口坐标线性插值
   - 保持社区质心相对稳定
```

---

## 3. 前端技术架构

### 3.1 页面结构

```html
<!DOCTYPE html>
<html>
<head>
  <style>/* CSS 样式 */</style>
</head>
<body>
  <div class="app">
    <header class="header">
      <h1>专利网络社区演化分析</h1>
    </header>
    
    <main class="main">
      <section class="visualization">
        <canvas id="bubbleCanvas"></canvas>
        <div class="tooltip" id="tooltip"></div>
      </section>
      
      <aside class="sidebar">
        <div class="modularity-chart">
          <svg id="modularitySvg"></svg>
        </div>
        <div class="community-details" id="detailsPanel">
          <!-- 动态内容 -->
        </div>
      </aside>
    </main>
    
    <footer class="timeline">
      <div class="timeline-controls">
        <button id="playBtn">▶</button>
        <button id="pauseBtn">⏸</button>
        <button id="resetBtn">⏮</button>
        <input type="range" id="timeSlider">
        <span id="timeLabel">时间: 0</span>
        <select id="speedSelect">
          <option value="500">正常</option>
          <option value="1000">慢速</option>
          <option value="250">快速</option>
        </select>
      </div>
    </footer>
  </div>
  
  <script>/* JavaScript 逻辑 */</script>
</body>
</html>
```

### 3.2 前端核心组件

| 组件 | 技术 | 职责 |
|---|---|---|
| 气泡图渲染 | Canvas 2D API | 社区气泡绘制、动画过渡、交互响应 |
| 模块度曲线 | SVG / D3.js | 模块度时间序列曲线图 |
| 时间轴控制 | 原生 JS | 播放、暂停、跳转、速度调节 |
| 详情面板 | 原生 JS + CSS | 选中社区信息展示 |
| 数据加载 | Fetch API | 异步获取分析数据 |

### 3.3 气泡动画逻辑

```
帧更新循环 (requestAnimationFrame):

1. 若正在播放
   - 计算当前帧进度 t (0~1)
   - 对每个社区气泡
     - pos = lerp(prev_pos, curr_pos, t)
     - radius = lerp(prev_radius, curr_radius, t)
     - opacity = fade_in/out
   - 渲染所有气泡

2. 若已暂停
   - 渲染当前时间点静态气泡

3. 检测鼠标交互
   - 悬停: 显示tooltip，高亮气泡
   - 点击: 更新详情面板
   - 滚轮: 缩放
   - 拖拽: 平移
```

---

## 4. API 接口设计

### 4.1 社区演化分析接口

```
GET /api/community/evolution

Query Parameters:
  - interval: number (默认 30) - 时间窗口间隔
  - window_size: number (默认 90) - 窗口大小
  - resolution: number (默认 1.0) - Louvain 分辨率

Response:
{
  "success": true,
  "data": {
    "timestamps": [1.0, 2.0, 3.0, ...],
    "snapshots": [
      {
        "timestamp": 1.0,
        "modularity": 0.6543,
        "communities": [
          {
            "id": "C001",
            "name": "半导体技术",
            "size": 42,
            "color": "#FF6B6B",
            "position": {"x": 0.25, "y": 0.45},
            "core_nodes": [
              {"id": "P001", "name": "...", "pagerank": 0.087},
              ...
            ]
          },
          ...
        ]
      },
      ...
    ]
  }
}
```

### 4.2 静态文件服务

```
GET /           → index.html
GET /static/*   → 静态资源
```

---

## 5. 数据流程

```
1. 用户访问 → 加载 index.html
2. 前端调用 /api/community/evolution
3. 后端:
   a. 提取多时间窗口的图快照
   b. 对每个快照执行 Louvain 算法
   c. 执行社区演化追踪，分配一致的颜色/ID
   d. 执行力导向布局，生成二维坐标
   e. 坐标时间平滑处理
   f. 返回 JSON 数据
4. 前端:
   a. 解析数据，初始化状态
   b. 启动动画循环
   c. 响应用户交互
```

---

## 6. 配色方案

**社区配色方案 (12 色循环):**
```
#FF6B6B  #4ECDC4  #45B7D1  #96CEB4
#FFEAA7  #DDA0DD  #98D8C8  #F7DC6F
#BB8FCE  #85C1E9  #F8B500  #00CED1
```

**界面配色:**
- 背景: `#0f172a` (深蓝黑)
- 文字: `#f1f5f9` (亮白)
- 辅助线: `#334155`
- 高光: `#3b82f6`

---

## 7. 性能优化策略

1. **后端:**
   - 增量计算：前一时间点社区作为初始猜测
   - 早停机制：模块度改进 < 1e-4 时终止
   - 结果缓存：相同参数请求复用计算结果

2. **前端:**
   - Canvas 分层渲染：背景层/气泡层/UI层
   - 离屏缓存：静态元素预渲染
   - 节流：鼠标移动事件节流
   - 降级：大数据量时降低动画精度
