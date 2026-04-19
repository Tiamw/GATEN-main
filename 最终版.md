## 1. 概述 (Executive Summary)

**HCAN (Hybrid Confidence-Aware Network)** 是一个针对长时序预测任务设计的增强型深度学习模型。

该模型采用 **"Backbone + Plugin"** 的设计范式：

1. **Backbone (骨干网络)**：支持多种主干模型（Informer、Autoformer、PatchTST、TimesNet 等），提取长序列的时间依赖特征。
2. **GeoHCAN (几何增强插件)**：这是一个即插即用（Plug-and-Play）的模块，通过**几何聚类**和**不确定性感知（Uncertainty Quantification）**来动态修正骨干网络的输出。

**核心创新点**在于引入了"不确定性门控残差"机制：当模型认为当前的特征在几何空间中"模棱两可"（高不确定性）时，会自动回退到骨干网络的原始输出，避免过度修正；反之则通过几何重构进行特征增强。

------

## 2. 整体数据流与骨干网络 (Backbone Architecture)

### 2.1 输入与编码

模型接收历史观测序列和时间标记（Mark），数据流维度如下：

- **Input**: $x_{enc} \in \mathbb{R}^{B \times L \times C}$ (Batch, Lookback, Variables)

- **Backbone**: 以 Informer 为例

  - **Encoder**: 采用 `ProbSparse Attention` 机制和 `ConvLayer` 蒸馏操作，将输入压缩并提取深层特征 $enc\_out$。
  - **Decoder**: 采用 `FullAttention` (Self & Cross) 处理预测序列。

- **Output Feature**: 从解码器输出中截取最后 $P$ 个预测步的特征：

  $$x = \text{dec\_feat} \in \mathbb{R}^{B \times P \times d_{model}}$$

  其中 $d_{model}=512$ 为隐层维度。

------

## 3. GeoHCAN 核心模块详解 (The Evidence & Geometry Engine)

GeoHCAN 模块接收 $x$ 作为输入，通过三个并行/串行路径进行处理。

### 3.1 特征投影与标准化 (Preprocessing)

为了在更紧凑的几何空间中计算相似度，首先进行降维和标准化。

1. **RevIN (可逆实例归一化)**:

   消除时间序列的非平稳性（Non-stationarity），使分布稳定。

   $$\mu = \text{mean}(x, \text{dim}=1), \quad \sigma = \text{std}(x, \text{dim}=1), \quad x_{norm} = \frac{x - \mu}{\sigma}$$

2. **Projection (低维映射)**:

   将高维特征映射到聚类空间（Latent Space）。

   $$Q = \text{LayerNorm}(\text{Linear}_{d_{model} \to d_{proj}}(x_{norm}))$$

   - $d_{proj}$ 为几何投影维度（默认 16），`LayerNorm` 由 `use_proj_ln` 参数控制（默认开启）。
   - **物理含义**: 提取出用于判断"模式类别"的 $d_{proj}$ 维核心向量，`LayerNorm` 将 $Q$ 锁定在固定量级，防止模长无序膨胀。

### 3.2 证据引擎与不确定性量化 (Evidence Engine)

这是模型的大脑，用于判断当前特征的"可信度"。

#### A. 相似度计算

计算查询向量 $Q$ 与 $N$ 个可学习质心 (Centroids) 之间的余弦相似度。

$$Q_n = \frac{Q}{||Q||}, \quad K_n = \frac{K}{||K||}$$

$$\text{sim\_cos} = Q_n \cdot K_n^T \in \mathbb{R}^{B \times P \times N}$$

其中 $N$ 为质心数量（默认 4，由 `num_fine` 参数控制）。

#### B. 自适应阈值与证据门控 (Adaptive Thresholding)

模型并不盲目接受所有相似度，而是基于当前 token 的统计特性设定阈值。

> **注意**: 以下计算使用的是 **梯度阻断** 后的 $Q_{ctrl} = Q.\text{detach}()$（由 `detach_temp=1` 控制），确保主损失不会通过温度控制路径反向操纵 $Q$ 的方向。

1. **自适应阈值**: 每个 token 对所有质心的平均余弦相似度

   $$thr_{ev} = \text{mean}(\text{sim\_cos\_ctrl}, \text{dim}=-1)$$

2. **方向门控 (Direction Gate)**:

   $$dir\_gate = \text{Softplus}((\text{sim\_cos\_ctrl} - thr_{ev}) \times \alpha)$$

   - **解释**: 只有相似度**高于该 token 平均水平**的匹配才被视为有效证据。$\alpha=5.0$ 为缩放因子，放大差异。

3. **证据生成**:

   $$evidence = dir\_gate \times \text{Softplus}(s_{ev})$$

   - $s_{ev}$ 为**可学习参数**（初始化 5.0），经 Softplus 确保非负。

#### C. 不确定性响应 (Uncertainty Response, $u_{resp}$)

基于证据理论（Evidence Theory），计算当前预测的不确定性。

$$u_{resp} = \frac{1}{1 + \ln(1 + \max(evidence) \times N)}$$

- **$N$**: 质心数。
- **公式解析**:
  - 当最大证据 $\max(evidence)$ 很大时（特征非常接近某个质心），分母变大，$u_{resp} \to 0$（**低不确定性**）。
  - 当最大证据很小时（特征游离在所有质心之外），分母趋近于1，$u_{resp} \to 1$（**高不确定性**）。

### 3.3 动态温度调节 (Dynamic Temperature)

不确定性直接影响注意力机制的"聚焦程度"。

$$T = 0.1 + 0.9 \times \sigma(slope \times (u_{resp} - thr_T))$$

- $slope$ 为**可学习参数**（初始化 20.0），控制响应灵敏度。
- $thr_T$ 为**可学习参数**（初始化 0.3），$u_{resp}$ 的中心点。注意：此 $thr_T$ 与 3.2B 中的证据阈值 $thr_{ev}$ 是**不同的参数**。
- **物理含义**:
  - **低不确定性**: $T$ 变小，Softmax 分布变尖锐，模型**坚决**地选择某一个质心进行重构。
  - **高不确定性**: $T$ 变大，Softmax 分布趋于均匀，模型**模糊**地利用所有质心的平均值，避免错误承诺。

### 3.4 几何重构 (Reconstruction Path)

利用计算出的注意力权重重构特征。

1. **选择锐化 (logits)**:

   $$logits = \text{sim\_cos} \times \text{Softplus}(s_{logits})$$

   - $s_{logits}$ 为**可学习参数**（初始化 3.0），控制选择锐度。有效锐度 = $s_{logits} / T$。

2. **注意力权重**:

   $$attn = \text{Softmax}(logits / T)$$

3. **几何基底重构**:

   $$H_{geo} = attn \cdot \text{Centroids}$$

   - 这是基于质心的理想化特征。

4. **偏移微调 (Offset)**:

   $$\text{offset} = \text{OffsetMLP}(Q_n)$$

   $$H_{recon} = H_{geo} + \text{offset}$$

   - **作用**: 质心只是离散的点，Offset 允许特征在质心周围进行连续空间的微调。
   - OffsetMLP 末层近零初始化，确保训练初期 offset ≈ 0。

5. **升维回归**:

   $$H_{final} = \text{Linear}_{d_{proj} \to d_{model}}(H_{recon})$$

------

## 4. 不确定性门控残差 (The Uncertainty-Gated Residual)

这是 HCAN 最关键的决策步骤：**决定听从 GeoHCAN 的建议，还是保持原样。**

### 公式

$$\text{inject\_gate} = (1 - u_{resp})^{\text{gate\_power}}$$

$$\text{Output} = \text{inject\_gate} \times H_{final} + x$$

- $\text{gate\_power}$ 由命令行参数 `--gate_power` 控制（不同骨干/序列长度最优值不同）。

### 行为分析 (以 gate_power=2 为例)

- **场景 1：高置信度 (Confidence High, $u_{resp} \approx 0.2$)**
  - $inject\_gate \approx 0.8^2 \approx 0.64$。
  - 模型认为几何重构特征 $H_{final}$ 很有价值，因此**大幅注入**修正信号。
- **场景 2：高不确定性 (Uncertainty High, $u_{resp} \approx 0.8$)**
  - $inject\_gate \approx 0.2^2 \approx 0.04$。
  - 模型承认自己看不懂当前的模式，因此**关闭注入通道**，退化为骨干网络的原始输出 ($Output \approx x$)，保证系统的鲁棒性。

------

## 5. 损失函数体系 (Optimization Objectives)

为了训练这个复杂的几何空间，采用了多任务损失：

$$L_{total} = L_{MSE} + \lambda_{ortho} \cdot L_{ortho} + \lambda_{latent} \cdot L_{latent}$$

1. **主损失 ($L_{MSE}$)**: 预测值与真实值的均方误差。

2. **正交损失 ($L_{ortho}$, $\lambda_{ortho}=0.01$)**:

   $$L_{ortho} = \text{MSE}(K_n K_n^T, I)$$

   - **目的**: 强迫 $N$ 个质心向量相互正交（不相关）。这防止了"模式坍塌"（所有质心都学成一样的），确保聚类空间覆盖面够广。

3. **潜在空间一致性损失 ($L_{latent}$, $\lambda_{latent}=0.001$)**:

   $$L_{latent} = 1 - \cos(H_{recon}, Q_{detached})$$

   - **目的**: 确保重构后的向量 $H_{recon}$ 在方向上与原始投影向量 $Q$ 保持一致，保证语义不漂移。$Q_{detached}$ 使用 stop-gradient 防止坍缩。

------

## 6. 初始化策略 (Initialization)

- **K-Means 预热**: 在正式训练前，使用前 50 个 Batch 的数据通过 Backbone + RevIN + Projection 提取特征，运行 K-Means 算法初始化 $N$ 个质心。
- **优势**: 避免了冷启动阶段质心随机游走导致的训练不稳定，加速收敛。

------

## 7. 关键可配置参数汇总

| 参数 | 含义 | 默认值 | 说明 |
|------|------|:---:|------|
| `d_proj` | 几何投影维度 | 16 | 7 特征数据集推荐 16 |
| `num_fine` | 质心数量 $N$ | 4 | 不同骨干可用 4 或 8 |
| `gate_power` | 注入门控指数 | 2 | 0=全量注入，越大越保守 |
| `use_proj_ln` | 投影后 LayerNorm | 1 | 锁定 $\|\|Q\|\|$ 量级 |
| `detach_temp` | 温度控制梯度阻断 | 1 | 防止主损失操纵温度 |
| `use_energy_gate` | 能量门控 | 0 | 7 特征数据集必须关闭 |
| `lambda_ortho` | 正交损失权重 | 0.01 | — |
| `lambda_latent` | 方向对齐损失权重 | 0.001 | — |



╔══════════════════════════════════════════════════════════════════════════════════╗
║                     HCAN 统一模型数据流 (以 Informer 骨干为例)                    ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║                                                                                ║
║  输入: x_enc [B, L, C]    x_mark_enc [B, L, 4]                                ║
║        x_dec [B, L'+P, C] x_mark_dec [B, L'+P, 4]   (L'=label_len)           ║
║                                                                                ║
║  ┌─────────────────────────── Backbone (Informer) ───────────────────────────┐  ║
║  │                                                                           │  ║
║  │  x_enc ──▶ DataEmbedding ──▶ [B, L, 512]                                │  ║
║  │               │                                                           │  ║
║  │               ▼                                                           │  ║
║  │  ┌─────── Encoder ───────┐                                                │  ║
║  │  │ ProbSparse Attention  │                                                │  ║
║  │  │ × e_layers (2层)      │──▶ enc_out [B, ?, 512]                         │  ║
║  │  │ + ConvLayer 蒸馏       │                                                │  ║
║  │  │ + LayerNorm           │                                                │  ║
║  │  └───────────────────────┘                                                │  ║
║  │                                                                           │  ║
║  │  x_dec ──▶ DataEmbedding ──▶ [B, L'+P, 512]                              │  ║
║  │               │                                                           │  ║
║  │               ▼                                                           │  ║
║  │  ┌─────── Decoder ───────┐                                                │  ║
║  │  │ FullAttention (Self)  │                                                │  ║
║  │  │ FullAttention (Cross) │◀── enc_out                                     │  ║
║  │  │ × d_layers (1层)      │                                                │  ║
║  │  │ + LayerNorm           │                                                │  ║
║  │  │ projection=None       │──▶ dec_out [B, L'+P, 512]                      │  ║
║  │  └───────────────────────┘                                                │  ║
║  │               │                                                           │  ║
║  │               ▼                                                           │  ║
║  │       截取 [-P:] ──▶ dec_feat [B, P, 512]  (d_model=512)                  │  ║
║  └───────────────────────────────────────────────────────────────────────────┘  ║
║                 │                                                               ║
║                 ▼                                                               ║
║  ┌──────────────────────── GeoHCAN (dft_layer.py) ───────────────────────────┐  ║
║  │                                                                           │  ║
║  │  x = dec_feat [B, P, 512]                                                │  ║
║  │                                                                           │  ║
║  │  ┌──── RevIN ────┐                                                        │  ║
║  │  │ μ = x.mean(dim=1)                                                     │  ║
║  │  │ σ = x.std(dim=1)                                                      │  ║
║  │  │ x_norm = (x-μ)/σ                                                      │  ║
║  │  └───────┬───────┘                                                        │  ║
║  │          ▼                                                                │  ║
║  │  ┌── Projection ──┐                                                       │  ║
║  │  │ Linear(512→d_proj)                                                     │  ║
║  │  │ + LayerNorm     │  (use_proj_ln=1 时启用)                               │  ║
║  │  └───────┬────────┘                                                       │  ║
║  │          ▼                                                                │  ║
║  │     Q [B, P, d_proj]                                                      │  ║
║  │          │                                                                │  ║
║  │    ┌─────┴─────────────────────────────────────┐                          │  ║
║  │    │                                           │                          │  ║
║  │    ▼                                           ▼                          │  ║
║  │ ═══════════════════                ═══════════════════════                 │  ║
║  │ Path A: Selection                  Path B: Evidence Engine                │  ║
║  │ ═══════════════════                ═══════════════════════                 │  ║
║  │                                                                           │  ║
║  │ Q_n = normalize(Q)                 Q_ctrl = Q.detach()    (detach_temp)   │  ║
║  │ K_n = normalize(K)                 Q_n_ctrl = normalize(Q_ctrl)           │  ║
║  │ [K: N centroids, d_proj]          sim_cos_ctrl = Q_n_ctrl @ K_n.T        │  ║
║  │                                                                           │  ║
║  │ sim_cos = Q_n @ K_n.T              ┌── Adaptive Threshold ──┐             │  ║
║  │ [B, P, N]                          │ thr_ev = mean(sim,     │             │  ║
║  │                                    │          dim=-1)       │             │  ║
║  │ logits = sim_cos                   └──────────┬─────────────┘             │  ║
║  │   × softplus(s_logits)                        ▼                           │  ║
║  │   [s_logits: 可学习, init=3.0]     dir_gate = softplus(                   │  ║
║  │                                      (sim_ctrl - thr_ev) × α=5.0)        │  ║
║  │                                                                           │  ║
║  │                                    evidence = dir_gate × softplus(s_ev)   │  ║
║  │                                    [s_ev: 可学习, init=5.0]               │  ║
║  │                                    [B, P, N]                              │  ║
║  │                                           │                               │  ║
║  │                                           ▼                               │  ║
║  │                              ╔═══ Track B (Control) ═══╗                  │  ║
║  │                              ║ max_ev = max(evidence)  ║                  │  ║
║  │                              ║ u_resp =                ║                  │  ║
║  │                              ║ 1/(1+ln(1+max_ev×N))   ║                  │  ║
║  │                              ╚══════════╤══════════════╝                  │  ║
║  │                                         ▼                                 │  ║
║  │                         ┌── Dynamic Temperature ──┐                       │  ║
║  │                         │ T = 0.1 + 0.9 ×         │                       │  ║
║  │                         │ σ(slope×(u_resp - thr_T))│                       │  ║
║  │                         │ [slope, thr_T: 可学习]   │                       │  ║
║  │                         │ [B, P, 1] ∈ [0.1, 1.0]  │                       │  ║
║  │                         └────────────┬─────────────┘                      │  ║
║  │                                      │                                    │  ║
║  │ ═══════════════ Path C: Reconstruction ═══════════════                    │  ║
║  │                                      │                                    │  ║
║  │  attn = softmax(logits / T)  ◀───────┘                                    │  ║
║  │  [B, P, N]                                                                │  ║
║  │       │                                                                   │  ║
║  │       ▼                                                                   │  ║
║  │  H_geo = attn @ Centroids        [B, P, d_proj]  (质心加权重构)           │  ║
║  │       │                                                                   │  ║
║  │       │    offset = OffsetMLP(Q_n) [B, P, d_proj] (偏移微调)              │  ║
║  │       │         │                                                         │  ║
║  │       ▼         ▼                                                         │  ║
║  │  H_recon = H_geo + offset         [B, P, d_proj]                         │  ║
║  │       │                                                                   │  ║
║  │       ▼                                                                   │  ║
║  │  H_final = Linear(d_proj→d_model)  [B, P, d_model]                       │  ║
║  │                                                                           │  ║
║  │ ═══════════════ Uncertainty-Gated Residual ═══════════════                │  ║
║  │                                                                           │  ║
║  │  inject_gate = (1 - u_resp) ^ gate_power    [B, P, 1]                    │  ║
║  │                                                                           │  ║
║  │    gate_power=2 时:                                                       │  ║
║  │    u_resp≈0.20 → gate≈0.64 (正常注入)                                     │  ║
║  │    u_resp≈0.50 → gate≈0.25 (抑制注入)                                     │  ║
║  │    u_resp≈0.80 → gate≈0.04 (几乎回退主干)                                 │  ║
║  │                                                                           │  ║
║  │  out = inject_gate × H_final + x  [B, P, d_model]                        │  ║
║  │        ~~~~~~~~~~~               ~~~                                      │  ║
║  │        GeoHCAN增强               主干残差                                  │  ║
║  │                                                                           │  ║
║  │ ─── Aux Losses ───                                                        │  ║
║  │  L_ortho  = MSE(K_n@K_n.T, I)          (质心正交性, λ=0.01)              │  ║
║  │  L_latent = 1 - cos(H_recon, Q.detach()) (方向对齐, λ=0.001)             │  ║
║  └───────────────────────────────────────────────────────────────────────────┘  ║
║                 │                                                               ║
║                 ▼                                                               ║
║  ┌──── Head ────┐                                                              ║
║  │ Linear(d_model→C) │──▶ output [B, P, C]                                    ║
║  └──────────────┘                                                              ║
║                                                                                ║
║ ═══════════════════════════ 训练总损失 ═══════════════════════════              ║
║                                                                                ║
║  L_total = MSE(output, y_true)                                                 ║
║          + λ_ortho(0.01)  × L_ortho                                           ║
║          + λ_latent(0.001) × L_latent                                          ║
║                                                                                ║
║ ═══════════════════ K-Means 初始化 (训练前) ═════════════════                   ║
║  50 batch → backbone → RevIN+Proj → K-Means(N clusters) → centroids           ║
║                                                                                ║
╚══════════════════════════════════════════════════════════════════════════════════╝
