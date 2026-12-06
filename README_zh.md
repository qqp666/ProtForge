# ProtForge v2.0

**基于 SE(3) 不变 3D 几何深度学习的蛋白质突变效应预测、空间上位性外推、保守离线模型优化与交互式 3D 神经工作台**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/qqp666/ProtForge/actions/workflows/ci.yml/badge.svg)](https://github.com/qqp666/ProtForge/actions/workflows/ci.yml)

[English](README.md) | [简体中文](README_zh.md)

<p align="center">
  <img src="docs/assets/studio-demo-zh.gif" alt="ProtForge Studio 3D 神经工作台实机演示" width="100%"/>
</p>

---

## 项目简介与核心科研创新

纯序列蛋白质语言模型（如 **ESM-2**）虽能学到进化保守约束，但在实际计算蛋白质工程中存在四大关键挑战：**缺乏 3D 立体微环境感知**、**难以泛化至多位点非加性上位性（Epistasis）**、**黑盒预测缺少校准不确定性**，以及**理性设计阶段易发生分布外（OOD）代理幻觉**。

为此，**ProtForge v2.0** 提出并完整实现了纯 PyTorch 端到端几何深度学习与保守离线优化框架，随仓库提供预训练通用权重（`checkpoints/geoepinet_v2_esm150m.pt`）以及全屏 **Three.js + 液态玻璃 3D 神经工作台**：

1. **`GeoEpiNet`（SE(3) 不变 3D 几何图注意力与神经上位性网络）**：
   - 从骨干坐标 $(N, C_\alpha, C)$ 为每个残基构造右手局部正交标架 $\mathbf{O}_i \in SO(3)$，在 $k$-NN 空间图边上编码 **41 维严格 SE(3) 平移旋转不变边特征**（16 维 $C_\alpha$ RBF 距离、12 维 $C_\beta$ RBF 距离、局部相对方向 $\mathbf{O}_i^\top \hat{\mathbf{d}}_{ij}$、相对旋转四元数 $\mathbf{q}_{ij}$ 与正弦序列距离）和 **18 维不变节点几何**。
   - 融合 **ESM-2 150M (`masked-marginal`)** 隐状态与 3 层边条件多头 **`GeoGATLayer`**，通过门控零样本残差主效应头与**严格置换不变、零初始化的双线性神经上位性头 `EpistasisAttentionHead`** 协同建模单点与高阶相互作用。
   - 针对异源 DMS 实验物理量纲不可通约的问题，提出尺度不变 **`CompositeRankingLoss`**（ListMLE 列表排序 + Pairwise Margin + 异方差 Huber NLL），并通过 **Deep Ensemble** 输出认知/偶然不确定性分解 $(\hat{\mu}, \hat{\sigma})$。
2. **保守离线模型优化（`ConservativeMBODesigner`）**：
   - 在多目标 NSGA-II 与 Gibbs-MCMC 采样器中引入不确定性悲观惩罚 **LCB（$\hat{\mu} - \lambda\hat{\sigma}$）**，在保护用户指定催化/结合位点的同时抑制高风险外推幻觉。
3. **无监督 3D 注意力与梯度物理可解释性**：
   - 直接提取训练后 `GeoGAT` 学到的 3D 空间边注意力权重与 Integrated Gradients，通过 Mann-Whitney U 检验定量验证其向催化中心与疏水核心的物理自发聚焦能力。
4. **ProtForge Studio（全屏液态玻璃 × 3D 神经脉冲网格工作台）**：
   - 基于 **FastAPI + React + TypeScript + Three.js + Framer Motion** 打造，支持高注意力边实时神经脉冲流光、点击残基同心涟漪与镜头弹簧聚焦、MBO 帕累托粒子轨迹动画及右上角一键 **中 / 英双语切换**。编译后的静态页面已直接内置在包内，用户执行 `protforge app` 即可启动，**无需安装 Node.js**。

---

## ProtForge Studio 3D 工作台实机展示

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/studio-zh-graph.png" alt="3D 脉冲图与残基热点诊断" width="100%"/>
      <br/><sub><b>3D 脉冲图</b>：GeoGAT 空间注意力流光、残基热点诊断与 20 种氨基酸替换谱。</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/studio-zh-epistasis.png" alt="组合突变与 3D 空间上位性分析" width="100%"/>
      <br/><sub><b>空间上位性</b>：组合突变预测、5 维物理与进化归因及空间耦合残基对分析。</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/studio-zh-mbo.png" alt="保守离线 MBO 帕累托前沿" width="100%"/>
      <br/><sub><b>保守 MBO 流</b>：LCB 悲观惩罚 NSGA-II 帕累托进化轨迹与 OOD 风险分级候选列表。</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/studio-zh-benchmarks.png" alt="12 蛋白 LOPO 与 Oracle 基准" width="100%"/>
      <br/><sub><b>科研基准</b>：内置 12 蛋白 LOPO 零样本泛化汇总与保守离线 MBO Oracle 实测对比。</sub>
    </td>
  </tr>
</table>

---

## 系统架构

```mermaid
flowchart TB
    subgraph Graph["1. SE(3) 不变 3D 蛋白图构建"]
        COORD["骨干坐标 (N, Cα, C, O, Cβ)"] --> FRAME["残基局部正交标架 O_i ∈ SO(3)"]
        FRAME --> EDGE["41 维不变边特征\n16-RBF(Cα) · 12-RBF(Cβ) · 局部方向 · 四元数 q_ij · 序列间距"]
        COORD --> NODEG["18 维不变节点几何\nsin/cos(φ,ψ,ω) · RSA · 接触密度 · 局部 Cβ"]
    end

    subgraph Backbone["2. 跨模态 GeoGAT 几何编码器"]
        ESM["ESM-2 150M (FP16 Masked-Marginal)\n残基隐状态 h_i + 对数似然比 Δℓ"] --> PROJ["跨模态投影层"]
        NODEG --> PROJ
        PROJ --> GAT["3 层 SE(3) GeoGAT\n边条件注意力 α_ij^(h) + 残差 FFN"]
        EDGE --> GAT
    end

    subgraph Heads["3. 残差主效应 + 双线性神经上位性 + 不确定性"]
        GAT --> MUT["突变表示 u_m"]
        MUT --> MAIN["门控 PLM 残差主效应头\nγ·Δℓ_ESM(m) + MLP_main(u_m)"]
        MUT --> EPI["置换不变双线性神经上位性头\ng(e_ab) · MLP_epi([u_a⊙u_b || u_a+u_b || e_ab])"]
        EDGE --> EPI
        MAIN --> OUT["Deep Ensemble 联合输出 (μ̂, σ̂_epistemic, σ̂_aleatoric)"]
        EPI --> OUT
    end

    subgraph Design["4. 保守离线 MBO 与 3D 神经工作台"]
        OUT --> LOSS["ListMLE + Pairwise Margin + Huber NLL"]
        OUT --> MBO["LCB-NSGA-II / LCB-Gibbs-MCMC (μ̂ - λσ̂)"]
        GAT --> WEB["FastAPI + Three.js 全屏液态玻璃工作台"]
    end
```

---

## RTX 4060 GPU 四大科研基准实测结果（12 个 ProteinGym 异源蛋白）

### 实验 1：12 蛋白严格留一法跨蛋白零样本泛化（LOPO）

测试第 $i$ 个蛋白时模型仅在其余 11 个完全异源蛋白上训练（`esm2_150m`, `masked-marginal`，3 成员集成）：

| 方法 | Spearman $\rho$ (均值 ± 标准差) | NDCG@10% | Top-10% Recall | AUROC | Paired Bootstrap $p$ | Wilcoxon $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BLOSUM62` | 0.1957 ± 0.0477 | 0.7474 | 0.1535 | 0.5925 | < 0.0001 | 0.00024 |
| `3D-Biophysics Rules`（v0.1 人工规则基线） | 0.3166 ± 0.0710 | 0.6641 | 0.1076 | 0.6508 | < 0.0001 | 0.00024 |
| `GeoGNN-Only`（消融：去除 PLM） | 0.3803 ± 0.0929 | 0.7328 | 0.1311 | 0.6877 | < 0.0001 | 0.00464 |
| `ESM-2 150M`（Zero-Shot Masked-Marginal） | 0.4235 ± 0.2070 | 0.7107 | 0.1652 | 0.6976 | 0.1045 | 0.23486 |
| `PLM-MLP`（消融：去除 3D 图编码） | 0.4511 ± 0.0872 | **0.7723** | 0.1658 | 0.7168 | < 0.0001 | 0.00464 |
| **`GeoEpiNet (Full)`（本文完整模型）** | **0.4802 ± 0.1010** | 0.7660 | **0.1724** | **0.7295** | — | — |

*核心结论：`GeoEpiNet` 将跨蛋白泛化波动标准差降低了一半（`0.1010` vs `0.2070`），并在统计学上显著超越去图消融 `PLM-MLP`（$p_{\text{boot}} < 0.0001$，$p_{\text{Wilcoxon}} = 0.00464$）；在结构主导蛋白上增益尤为显著：`YAP1 WW`（`0.5261` vs `0.4257`）、`PABP RRM2`（`0.6111` vs `0.5466`）、`TEM-1`（`0.6938` vs `0.6338`）。*

<p align="center">
  <img src="benchmarks/results/lopo_bar_comparison.png" alt="12蛋白 LOPO 跨蛋白对比" width="49%"/>
  <img src="benchmarks/results/lopo_heatmap.png" alt="12蛋白逐项 Spearman 热图" width="49%"/>
</p>

---

### 实验 2：低阶突变到组合多位点上位性外推

在仅观测单突变与异源蛋白数据的设定下，外推预测完全未见过的多位点组合突变（每蛋白 2,500 条组合突变）：

| 数据集 | ESM-2 150M (线性相加) | GeoEpiNet (无上位性头) | GeoEpiNet (完整版 + 双线性上位性头) |
| :--- | :---: | :---: | :---: |
| **GB1 (Olson 2014)** | -0.0128 | **0.8678** (NDCG@10% 0.9415) | 0.8640 (**NDCG@10% 0.9460**) |
| **avGFP (Sarkisyan 2016)** | 0.1160 | **0.7683** (NDCG@10% 0.9435) | 0.6584 (NDCG@10% 0.9331) |
| **PABP RRM2 (Melamed 2013)** | 0.5684 | 0.8095 | **0.8261** (空间接触 $<8\,\text{\AA}$: **0.8488**) |
| **YAP1 WW (Araya 2012)** | 0.4598 | 0.5680 | **0.5917** (接触对 Top-10% 召回: **0.3721**) |

---

### 实验 3：保守离线模型优化（Conservative Offline MBO）Oracle 评测

参照 Design-Bench 协议，代理集成模型**仅能看到 $\le 70\%$ 分位数**的中低适应度变体（`GB1 max_seen = 0.090`，`avGFP max_seen = 3.627`），并在隐藏的真实 DMS 全景观 Oracle 上评测 Top-30 生成结果：

| 数据集 | 优化策略 | Oracle Top-1 | Oracle Top-10 均值 | 超越训练集发现率 | OOD 失败率 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **GB1 (Olson 2014)** | 随机采样 | 0.9543 | 0.1504 | 20.0% | 60.0% |
| | 朴素优化 ($\lambda=0$) | **1.6350** | 1.1453 | **86.7%** | **0.0%** |
| | **保守 LCB ($\lambda=0.5$)** | **1.6350** | **1.1487** | **86.7%** | **0.0%** |
| **avGFP (Sarkisyan 2016)** | 随机采样 | 3.8037 | 3.6678 | 20.0% | 60.0% |
| | 朴素优化 ($\lambda=0$) | **4.0080** | 3.7690 | 73.3% | **0.0%** |
| | **保守 LCB ($\lambda=1.0$)** | **4.0080** | **3.7707** | **76.7%** | **0.0%** |

---

### 实验 4：无监督 3D GeoGAT 注意力物理富集验证

训练过程未输入任何活性位点标签，模型自发将高注意力聚焦至**功能催化微环境（$<8\,\text{\AA}$）**与**疏水折叠核心**：
- **TEM-1 催化中心邻域（S70/K73/S130/E166）**：Top-20% 注意力富集 **2.02 倍**（Mann-Whitney U $p = 8.65 \times 10^{-4}$）。
- **GB1 IgG 结合界面**：**1.33 倍**富集（$p = 0.0325$）；疏水核心 **1.51 倍**（$p = 7.52 \times 10^{-7}$）。
- **疏水折叠核心跨蛋白检验**：PTEN ($p = 1.04 \times 10^{-34}$)、avGFP ($p = 7.02 \times 10^{-21}$)、TEM-1 ($p = 7.05 \times 10^{-16}$)、UBC9 ($p = 5.03 \times 10^{-13}$)、H-Ras ($p = 3.42 \times 10^{-7}$)。

<p align="center">
  <img src="benchmarks/results/epistasis_distance_ablation.png" alt="上位性外推实验" width="32%"/>
  <img src="benchmarks/results/mbo_oracle_comparison.png" alt="保守离线 MBO 评测" width="32%"/>
  <img src="benchmarks/results/attention_enrichment.png" alt="3D 注意力物理富集" width="32%"/>
</p>

---

## 安装与快速上手

推荐使用 **Python 3.10–3.12**（终端用户无需安装 Node.js）：

```bash
git clone https://github.com/qqp666/ProtForge.git
cd ProtForge
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

# 若有 NVIDIA 显卡，推荐安装 CUDA 版 PyTorch（FP16 加速）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 安装 ProtForge 与开发测试依赖
pip install -e ".[dev]"
```

*(国内网络可设置 `HF_ENDPOINT=https://hf-mirror.com` 加速拉取 ESM-2 权重与 ProteinGym 数据集。)*

### 一键启动 3D 液态玻璃神经工作台

```bash
protforge app --port 8000
```

浏览器打开 `http://127.0.0.1:8000` 即可交互探索 3D 蛋白、点击残基、查看神经脉冲注意力边及运行保守 MBO（支持右上角 EN / 中文切换）。

### CLI 命令行与一键复现 GPU 实验

```bash
# 命令行预测单/组合突变
protforge predict --pdb benchmarks/data/1pga_gb1.pdb --mutations "V39A,D40N,V39A:D40N:V54A" --model esm2_150m

# 一键复现 12 蛋白 LOPO、上位性外推与保守 MBO 基准
protforge eval-lopo --config configs/geoepinet_lopo_12proteins.yaml
protforge eval-epistasis --config configs/epistasis_extrapolation.yaml
protforge eval-mbo --config configs/conservative_mbo.yaml
```

### 单元测试与代码检查

```bash
ruff check src tests benchmarks
pytest -v --cov=protforge tests/
```

---

## 协议与引用

本项目采用 [MIT License](LICENSE) 开源，学术引用详见 [CITATION.cff](CITATION.cff)。
