<div align="center">

<img src="docs/assets/hero-banner-zh.svg" alt="ProtForge v2.0 封面横幅" width="100%"/>

<br/>

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B%20CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Studio%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Three.js](https://img.shields.io/badge/Three.js-3D%20Neural%20UI-000000?style=for-the-badge&logo=threedotjs&logoColor=white)](https://threejs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)
[![CI](https://github.com/qqp666/ProtForge/actions/workflows/ci.yml/badge.svg?style=for-the-badge)](https://github.com/qqp666/ProtForge/actions/workflows/ci.yml)

<br/>

[English](README.md) | **简体中文**

<br/>

**[核心亮点](#-核心指标速览)** · **[视频与 3D 工作台](#-视频讲解与-3d-交互式工作台)** · **[科研动机](#-一科研动机与能力对比)** · **[模型原理](#-二系统架构与数学原理)** · **[五大基准实测](#-三五大科研基准与消融实验结果)** · **[工程架构](#-四工程结构技术栈与测试验证)** · **[快速上手](#-五安装配置与快速上手)**

</div>

---

## 📊 核心指标速览

> **一句话概括**：**ProtForge v2.0** 将 **SE(3) 严格平移旋转不变 3D 蛋白图神经网络（`GeoEpiNet`）**、**ESM-2 150M 蛋白质语言模型**、**不确定性感知保守离线模型优化（LCB-NSGA-II / Gibbs-MCMC）** 与 **Three.js 液态玻璃 3D 神经工作台** 融为一体，打通从单点/组合突变效应预测、机理归因解释到低风险理性序列设计的完整闭环。

| 核心评测维度 | ProtForge v2.0 实测表现 | 对比基线与关键提升 |
| :--- | :---: | :--- |
| **12 蛋白 LOPO 零样本泛化** | **Spearman ρ = 0.4802 ± 0.1010** | 跨蛋白泛化波动方差较纯 `ESM-2 150M` (std 0.2070) **降低 51%**；显著优于去图消融 `PLM-MLP` (p<sub>boot</sub> < 0.0001) |
| **多位点空间上位性外推** | **GB1 NDCG@10% = 0.9460** / **PABP < 8 Å ρ = 0.8488** | 仅见单点突变即可准确外推 2,500 条组合变体（纯线性 ESM-2 在 GB1 上仅 ρ = -0.0128） |
| **保守离线 MBO 理性设计** | **OOD 失败率 0.0%** / **GB1 Top-1 = 1.6350** | 仅观测 ≤ 70% 分位数样本仍稳定超越训练集上限（GB1 发现率 **86.7%**，随机搜索 OOD 失败率达 60.0%） |
| **无监督 3D 注意力可解释性** | **TEM-1 催化邻域 2.02× 富集** (p = 8.65×10<sup>-4</sup>) | 训练零活性位点标签，注意力自发聚焦至结合界面与疏水折叠核心（PTEN 核心富集 p = 1.04×10<sup>-34</sup>） |

---

## 🎬 视频讲解与 3D 交互式工作台

### 2 分钟全流程配音讲解与实机演示视频

> **提示**：视频包含中文配音讲解与科技感背景音乐，涵盖科研痛点对比、SE(3) 几何架构拆解、Three.js 3D 工作台全景与面板特写、五大基准实验对比及完整五步安装指南。

https://github.com/user-attachments/assets/e361b6f7-b3ca-4f7b-8add-4ecbeab0223d

### 全屏液态玻璃 3D 神经工作台实机动态预览

<p align="center">
  <img src="docs/assets/studio-demo-zh.gif" alt="ProtForge Studio 3D 神经工作台四界面轮播演示" width="100%"/>
</p>

### 四大交互模块实机截屏与功能矩阵

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/studio-zh-graph.png" alt="3D 脉冲图与残基热点诊断" width="100%"/>
      <br/><sub><b>① 3D 神经脉冲图（3D Graph）</b>：实时脉冲流光展示 GeoGAT 注意力拓扑，点击任意残基触发镜头弹簧聚焦，右侧显示 20 种氨基酸饱和替换谱与 Top 3D 接触对；顶部支持输入 UniProt 编号（如 <code>P62987</code>）一键拉取 AlphaFold 结构或上传本地 PDB/mmCIF。</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/studio-zh-epistasis.png" alt="组合突变与 3D 空间上位性分析" width="100%"/>
      <br/><sub><b>② 空间上位性诊断（Epistasis）</b>：输入任意多点组合突变（如 <code>V39A:D40N:V54A</code>），同步返回预测均值 μ̂、认知/总不确定性 σ̂ 与 LCB 下界，并拆解为进化保守、埋藏堆积、静电、骨架张力与空间上位性 5 维归因柱状图。</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/studio-zh-mbo.png" alt="保守离线 MBO 帕累托前沿" width="100%"/>
      <br/><sub><b>③ 保守离线 MBO 设计流（MBO Stream）</b>：支持调节 LCB 悲观系数 λ、最大突变数与锁定催化/结合保护位点；一键运行 LCB-NSGA-II 并动态回放 16 代帕累托粒子收敛轨迹，候选序列按 OOD 风险自动分级。</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/studio-zh-benchmarks.png" alt="12 蛋白 LOPO 与 Oracle 基准" width="100%"/>
      <br/><sub><b>④ 科研基准面板（Benchmarks）</b>：内置 12 蛋白 ProteinGym 跨蛋白 LOPO 零样本汇总表与保守离线 MBO Oracle 实测表，支持右上角一键切换 <b>中 / 英双语</b>，并可随时导出高清 3D 视图快照。</sub>
    </td>
  </tr>
</table>

| 工作台模块 | 核心输入 | 实时计算输出 | 解决的工程与科研需求 |
| :--- | :--- | :--- | :--- |
| **3D 脉冲图** | 内置蛋白 / UniProt ID / 上传 PDB/mmCIF | `19 × L` 全饱和突变扫描热图、残基注意力权重、Top-64 3D 脉冲边 | 快速定位结构敏感热点与高收益单点突变，直观观察模型关注的 3D 关键接触 |
| **空间上位性** | 多点组合突变字符串（`A1W:I2K`）与 λ | 集成均值 μ̂、认知不确定性 σ̂<sub>epi</sub>、LCB 分数、5 维归因与空间距离对 | 判断多位点突变是协同增效还是空间冲突，解释物理机制来源 |
| **保守 MBO 流** | 悲观惩罚 λ、突变上限、保护位点列表 | 16 代进化轨迹帧、帕累托最优前沿、低/中 OOD 风险分级候选变体 | 在保护活性中心的前提下安全搜索多目标高适应度组合变体 |
| **科研基准** | 自动读取 `benchmarks/results/*.csv` | LOPO 汇总与 Oracle Top-10 对比列表 | 在线核验模型跨蛋白泛化与防幻觉性能 |

---

## 🔬 一、科研动机与能力对比

纯序列蛋白质语言模型（如 **ESM-2**）通过掩码语言建模学到了宏观进化保守规律，但在真实计算蛋白质工程场景下仍面临四大核心瓶颈：

1. **缺乏 3D 立体微环境感知**：序列距离遥远的残基在折叠空间中可能紧密接触（< 8 Å），纯序列模型无法感知局部二面角张力、溶剂可及性（RSA）与疏水核心埋藏状态。
2. **线性加和假设难以捕捉高阶上位性**：零样本对数似然比（LLR）默认多位点突变效应简单相加，面对非加性协同或空间位阻冲突（如 GB1 组合突变）时相关性可跌至接近零甚至负值。
3. **异源实验尺度不可通约且缺少校准不确定性**：不同深突变扫描（DMS）实验的适应度指标单位各异（荧光强度、生长速率、结合力），黑盒点估计既难跨蛋白联合训练，也无法识别外推区域的预测置信度。
4. **理性设计阶段易受分布外（OOD）代理幻觉误导**：在仅观测中低适应度序列的离线优化设定下，朴素优化器容易钻入代理模型高估的未知序列盲区，导致湿实验验证大面积失败。

| 能力维度 | `BLOSUM62` | `ESM-2 150M` (Zero-Shot) | `3D-Biophysics Rules` (v0.1) | **ProtForge v2.0 (`GeoEpiNet`)** |
| :--- | :---: | :---: | :---: | :---: |
| 进化序列保守性先验 | ⚠️ 静态替换矩阵 | ✅ 上下文掩码边缘似然 | ❌ 无语言模型先验 | ✅ 门控 PLM 残差融合先验 |
| 严格 SE(3) 3D 立体几何感知 | ❌ 无结构输入 | ❌ 纯一维序列输入 | ⚠️ 人工经验打分规则 | ✅ 局部正交标架 + 41 维不变边特征 |
| 非加性组合上位性外推 | ❌ 线性相加 | ❌ 线性相加 | ⚠️ 简化距离惩罚 | ✅ 置换不变双线性神经上位性头 |
| 异源 DMS 尺度不变训练 | ❌ 无训练 | ❌ 无微调 | ❌ 固定权重 | ✅ ListMLE + Margin + 异方差 Huber |
| 认知 / 偶然不确定性分解 | ❌ 点估计 | ❌ 无不确定性 | ❌ 点估计 | ✅ Deep Ensemble (μ̂, σ̂<sub>epi</sub>, σ̂<sub>ale</sub>) |
| 保守防 OOD 离线设计 & 3D UI | ❌ 无 | ❌ 无 | ⚠️ 仅基础 NSGA-II | ✅ LCB-NSGA-II / MCMC + 3D 神经工作台 |

---

## 🏛️ 二、系统架构与数学原理

### 1. 模型计算图架构

```mermaid
flowchart TB
    subgraph Graph["1. SE(3) 不变 3D 蛋白图构建 · protein_graph.py"]
        COORD["骨干坐标 (N, Cα, C, O, Cβ)\nGly 虚拟 Cβ + Shrake-Rupley SASA"] --> FRAME["残基右手局部正交标架 O_i ∈ SO(3)"]
        FRAME --> EDGE["41 维严格不变边特征 e_{i→j}\n16-RBF(Cα) · 12-RBF(Cβ) · O_i^T d̂_{ij} · 四元数 q_{ij} · 序列间距"]
        COORD --> NODEG["18 维不变节点几何 v_i^geo\nsin/cos(φ,ψ,ω) · RSA/埋藏/接触度 · 二级结构 · 局部 Cβ · pLDDT"]
    end

    subgraph Backbone["2. 跨模态 GeoGAT 几何编码器 · geo_gat.py"]
        ESM["ESM-2 150M (FP16 Masked-Marginal)\n残基隐状态 h_i^ESM + 对数似然比 Δℓ_ESM"] --> PROJ["跨模态线性投影 → z_i^(0) ∈ R^128"]
        NODEG --> PROJ
        PROJ --> GAT["3 层 Pre-LN 边条件多头 GeoGAT (H=4)\n输出节点表征 z_i^(L) 与空间注意力 α_{ij}^(h)"]
        EDGE --> GAT
    end

    subgraph Heads["3. 门控残差主效应 + 双线性上位性 + 集成不确定性 · geoepinet.py"]
        GAT --> MUT["突变嵌入 u_m = MLP([z_i^(L) || ΔE || E_a⊙E_w || Δℓ_ESM])"]
        MUT --> MAIN["门控主效应头\nγ·Δℓ_ESM(m) + MLP_main(u_m)"]
        MUT --> EPI["置换不变距离门控双线性上位性头\ng(e_ab^sym) · MLP_epi([u_a⊙u_b || u_a+u_b || e_ab^sym])"]
        EDGE --> EPI
        MAIN --> OUT["3 成员 Deep Ensemble 输出\n(μ̂, σ̂_epistemic, σ̂_aleatoric)"]
        EPI --> OUT
    end

    subgraph Design["4. 尺度不变训练 · 保守 MBO · 3D 工作台"]
        OUT --> LOSS["CompositeRankingLoss\nListMLE + Pairwise Margin + 异方差 Huber NLL"]
        OUT --> MBO["ConservativeMBODesigner\nLCB(M) = μ̂ - λσ̂ (NSGA-II / Gibbs-MCMC)"]
        GAT --> WEB["FastAPI + React + Three.js 液态玻璃工作台"]
    end
```

### 2. 科研与工程全流程数据流

```mermaid
flowchart LR
    A["输入源\n内置 PDB / AlphaFold ID / 上传 PDB"] --> B["3D 结构解析\nBiopython + Shrake-Rupley SASA + 二面角"]
    B --> C["图与表征构建\nSE(3) k-NN 图 + ESM-2 150M 缓存推理"]
    C --> D["GeoEpiNet 集成推断\n19×L 饱和扫描 + 组合上位性 + 注意力提取"]
    D --> E["保守离线优化\n锁定功能位点 + LCB-NSGA-II 搜索帕累托前沿"]
    E --> F["交互式可视化与导出\nThree.js 3D 脉冲图 / 5 维归因 / CSV 与快照"]
```

### 3. 核心数学建模细节（点击展开推导）

<details>
<summary><b>📐 展开 1：局部正交标架与严格 SE(3) 平移旋转不变特征（41 维边 + 18 维节点）</b></summary>

对每个残基 i，利用骨干原子坐标 (N<sub>i</sub>, C<sub>α,i</sub>, C<sub>i</sub>) 通过 Gram-Schmidt 正交化构造右手局部正交标架 O<sub>i</sub> ∈ SO(3)：

1. 第一基向量沿 C<sub>α</sub> → C 键方向：u<sub>i</sub> = (C<sub>i</sub> − C<sub>α,i</sub>) / ‖C<sub>i</sub> − C<sub>α,i</sub>‖<sub>2</sub>。
2. 第二基向量将 C<sub>α</sub> → N 向量对 u<sub>i</sub> 施密特正交化并单位化，得到 e<sub>i,2</sub>。
3. 第三基向量通过外积构造右手系：O<sub>i</sub> = [u<sub>i</sub>, e<sub>i,2</sub>, u<sub>i</sub> × e<sub>i,2</sub>]。

在任意全局 3D 刚体变换 x ↦ Rx + t（R ∈ SO(3)）下，局部标架满足等变性 O<sub>i</sub> ↦ RO<sub>i</sub>，因此跨残基相对量严格不变（已由 [test_se3_invariance.py](tests/test_se3_invariance.py) 在随机旋转平移下验证至浮点精度 < 10<sup>-5</sup>）：

| 特征类别 | 维度 | 具体构成 |
| :--- | :---: | :--- |
| **41 维有向边特征** e<sub>i→j</sub> (K=16) | 16 + 12 | 16 维 C<sub>α</sub> 高斯径向基函数 RBF（2–20 Å）+ 12 维 C<sub>β</sub> RBF（2–16 Å） |
| | 3 + 4 | 局部相对单位方向 O<sub>i</sub><sup>T</sup> d̂<sub>ij</sub> + 相对旋转矩阵 O<sub>i</sub><sup>T</sup> O<sub>j</sub> 转换的规范单位四元数 q<sub>ij</sub> (q<sub>w</sub> ≥ 0) |
| | 6 | 有符号正弦序列距离编码与对数序列跨度 log(1 + \|j − i\|) |
| **18 维节点几何特征** v<sub>i</sub><sup>geo</sup> | 6 + 3 | 骨干二面角 sin/cos(φ<sub>i</sub>, ψ<sub>i</sub>, ω<sub>i</sub>) + Shrake-Rupley RSA / 埋藏度 / 归一化接触数 |
| | 3 + 3 + 3 | 3 态二级结构独热编码 (H/E/C) + 局部 C<sub>β</sub> 矢量 O<sub>i</sub><sup>T</sup>(C<sub>β,i</sub> − C<sub>α,i</sub>) + 归一化 pLDDT/序列位置 |

</details>

<details>
<summary><b>🧠 展开 2：GeoGAT 编码器、门控残差主效应与置换不变双线性上位性头</b></summary>

1. **跨模态融合与 GeoGAT 消息传递**：将 ESM-2 150M 的 `masked-marginal` 残基隐状态 h<sub>i</sub><sup>ESM</sup> 与 18 维几何特征 v<sub>i</sub><sup>geo</sup> 拼接投影至 128 维，经过 3 层 Pre-LayerNorm 边条件多头图注意力（H = 4 头），同时更新节点表征 z<sub>i</sub><sup>(L)</sup> 与边向量，并导出可用于物理可解释性分析的空间注意力矩阵 α<sub>ij</sub><sup>(h)</sup>。
2. **门控零样本残差主效应头**：对单个替换 m = (i, w → a)，构建突变表示 u<sub>m</sub> = MLP([z<sub>i</sub><sup>(L)</sup> ‖ E<sub>a</sub> − E<sub>w</sub> ‖ E<sub>a</sub> ⊙ E<sub>w</sub> ‖ Δℓ<sub>ESM</sub>(m)])，在零样本对数似然比先验上施加结构残差修正：y<sub>main</sub>(m) = γ · Δℓ<sub>ESM</sub>(m) + MLP<sub>main</sub>(u<sub>m</sub>)。
3. **置换不变双线性神经上位性头**：针对任意多点组合突变 M（\|M\| ≥ 2），对每对无序位点 {a, b} ⊂ M 计算对称边特征 e<sub>ab</sub><sup>sym</sup> = 0.5(e<sub>a→b</sub> + e<sub>b→a</sub>)，并通过对称交互特征与空间距离门控计算非加性上位性：
   Δy<sub>epi</sub>(a, b) = σ(MLP<sub>gate</sub>(e<sub>ab</sub><sup>sym</sup>)) · MLP<sub>epi</sub>([u<sub>a</sub> ⊙ u<sub>b</sub> ‖ u<sub>a</sub> + u<sub>b</sub> ‖ e<sub>ab</sub><sup>sym</sup>])。
   该交互头满足严格的排列对称性（`A1W:I2K` 与 `I2K:A1W` 输出完全一致），且输出层零初始化以保证训练初期不破坏加性先验。

</details>

<details>
<summary><b>⚖️ 展开 3：尺度不变联合排序损失与 Deep Ensemble 不确定性分解</b></summary>

为解决不同蛋白 DMS 实验指标量纲与分布尺度不一致的问题，`CompositeRankingLoss` 在每个实验批次内（batch size = 768）联合优化三项损失：

1. **ListMLE 列表排序似然**：直接最大化真实适应度排序下的 Plackett-Luce 排列概率，天然对任意单调仿射变换保持尺度不变。
2. **Pairwise Softplus Margin 排序损失**：显式惩罚同实验内高/低适应度变体对的相对倒序误差。
3. **实验内 Z-Score 异方差 Huber NLL**：同时回归变体得分与偶然不确定性对数方差 log σ̂<sub>ale</sub><sup>2</sup>(M)。

独立训练 E = 3 个集成成员后，对任意候选变体 M 同时得到集成均值 μ̂(M)、成员间方差刻画的**认知不确定性** σ̂<sub>epi</sub>(M) 与 **偶然不确定性** σ̂<sub>ale</sub>(M)，总不确定性为 σ̂<sub>total</sub>(M) = √(σ̂<sub>epi</sub><sup>2</sup> + σ̂<sub>ale</sub><sup>2</sup>)。

</details>

<details>
<summary><b>🛡️ 展开 4：保守离线模型优化（LCB-NSGA-II 与位点保护）</b></summary>

在离线蛋白质工程中，模型只见过有限历史实验数据。若直接最大化代理模型预测均值 μ̂(M)，优化器极易寻找认知不确定性极大的分布外幻觉点。`ConservativeMBODesigner` 引入悲观下界目标：

LCB(M) = μ̂(M) − λ · σ̂<sub>total</sub>(M)

在多目标 **NSGA-II** 与 **Gibbs-MCMC** 搜索中，协同优化三项指标：① 保守适应度 LCB(M) 最大化、② 序列可开发性变化 Δ Developability（溶解度指数 + 等电点稳定性 + 净电荷平衡）最大化、③ 突变数量惩罚 −\|M\|（鼓励以更少突变达到更高收益），同时硬约束跳过用户锁定的功能/催化关键残基位点。

</details>

---

## 📈 三、五大科研基准与消融实验结果

以下所有结果均在 NVIDIA RTX 4060 Laptop GPU 上基于 12 个异源 ProteinGym 真实 DMS 实验数据集实测生成，原始数据与绘图脚本全部保存在 [`benchmarks/`](benchmarks/) 目录中。

### 实验 1：12 蛋白严格留一法跨蛋白零样本泛化（LOPO）

每次评测第 i 个目标蛋白时，模型仅在其余 **11 个完全异源蛋白** 上训练，完全不接触目标蛋白的任何突变数据（`esm2_150m`, `masked-marginal`, 3 成员集成）：

| 方法 | Spearman ρ (均值 ± 标准差) | NDCG@10% | Top-10% Recall | AUROC | Paired Bootstrap p vs. Full | Wilcoxon p vs. Full |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BLOSUM62` | 0.1957 ± 0.0477 | 0.7474 | 0.1535 | 0.5925 | < 0.0001 | 0.00024 |
| `3D-Biophysics Rules` (v0.1 基线) | 0.3166 ± 0.0710 | 0.6641 | 0.1076 | 0.6508 | < 0.0001 | 0.00024 |
| `GeoGNN-Only` (消融：去除 PLM) | 0.3803 ± 0.0929 | 0.7328 | 0.1311 | 0.6877 | < 0.0001 | 0.00464 |
| `ESM-2 150M` (Zero-Shot) | 0.4235 ± 0.2070 | 0.7107 | 0.1652 | 0.6976 | 0.1045 | 0.23486 |
| `PLM-MLP` (消融：去除 3D 图编码) | 0.4511 ± 0.0872 | **0.7723** | 0.1658 | 0.7168 | < 0.0001 | 0.00464 |
| **`GeoEpiNet (Full)` (本文完整模型)** | **0.4802 ± 0.1010** | 0.7660 | **0.1724** | **0.7295** | — | — |

<p align="center">
  <img src="benchmarks/results/lopo_bar_comparison.png" alt="12蛋白 LOPO 宏平均多指标对比" width="49%"/>
  <img src="benchmarks/results/lopo_heatmap.png" alt="12蛋白逐项 Spearman 热图" width="49%"/>
</p>

<details>
<summary><b>📋 点击展开 12 个蛋白家族逐项 LOPO Spearman ρ 详细实测数据（来源：lopo_12proteins.csv）</b></summary>

| 目标蛋白数据集 | 变体数 | `BLOSUM62` | `3D-Biophysics` | `ESM-2 150M` | `GeoGNN-Only` | `PLM-MLP` | **`GeoEpiNet (Full)`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GB1 (Olson 2014)` | 1,026 | 0.1972 | 0.3526 | -0.0419 | 0.3796 | 0.4014 | **0.4083** |
| `avGFP (Sarkisyan 2016)` | 1,081 | 0.2286 | 0.2815 | 0.0536 | **0.4388** | 0.2828 | 0.3215 |
| `PABP RRM2 (Melamed 2013)` | 1,187 | 0.1800 | 0.4442 | 0.4823 | 0.4627 | 0.5466 | **0.6111** |
| `YAP1 WW (Araya 2012)` | 362 | 0.1477 | 0.1631 | **0.5758** | 0.4153 | 0.4257 | 0.5261 |
| `TEM-1 (Stiffler 2015)` | 2,500 | 0.2790 | 0.3807 | 0.6621 | 0.5063 | 0.6338 | **0.6938** |
| `Ubiquitin (Mavor 2016)` | 1,196 | 0.1352 | 0.2376 | **0.5278** | 0.2090 | 0.3831 | 0.4019 |
| `CcdB (Tripathi 2016)` | 1,663 | 0.1847 | 0.3511 | 0.4623 | 0.2381 | 0.4687 | **0.5092** |
| `H-Ras (Bandaru 2017)` | 2,500 | 0.1926 | 0.3325 | **0.5063** | 0.4302 | 0.4603 | 0.4582 |
| `SUMO1 (Weile 2017)` | 1,700 | 0.2168 | 0.3045 | **0.5325** | 0.4243 | 0.4368 | 0.4322 |
| `UBC9 (Weile 2017)` | 2,500 | 0.2743 | 0.3075 | 0.4028 | 0.2716 | **0.4337** | 0.4244 |
| `NUDT15 (Suiter 2020)` | 2,500 | 0.1353 | 0.3444 | 0.4637 | 0.4203 | 0.5121 | **0.5321** |
| `PTEN (Matreyek 2021)` | 2,500 | 0.1771 | 0.2989 | **0.4552** | 0.3674 | 0.4278 | 0.4440 |

*关键洞察：当纯语言模型 `ESM-2 150M` 在 `GB1` (-0.0419) 和 `avGFP` (0.0536) 上出现灾难性失效时，`GeoEpiNet` 凭借 3D 几何拓扑约束稳定保持 0.4083 与 0.3215，同时在结构密集型酶/结合域（`TEM-1` 0.6938、`PABP RRM2` 0.6111、`NUDT15` 0.5321、`CcdB` 0.5092）上刷新全场最佳成绩。*

</details>

---

### 实验 2：低阶单点到高阶组合上位性外推（Epistasis Extrapolation）

模型仅观测单突变与异源蛋白数据，直接在 **2,500 条未见过的多点组合突变** 上评估，并进一步拆解 **3D 空间接触对（< 8 Å）** 表现：

| 数据集 | ESM-2 150M (线性相加) | GeoEpiNet (无上位性头) | GeoEpiNet (完整版 + 双线性上位性头) | 空间接触对 (< 8 Å) 专项提升 |
| :--- | :---: | :---: | :---: | :--- |
| **GB1 (Olson 2014)** | -0.0128 | **0.8678** (NDCG@10% 0.9415) | 0.8640 (**NDCG@10% 0.9460**) | Top-10% 召回率由 0.605 提升至 **0.632** |
| **avGFP (Sarkisyan 2016)** | 0.1160 | **0.7683** (NDCG@10% 0.9435) | 0.6584 (NDCG@10% 0.9331) | 全集大幅超越纯序列线性相加 (+0.65) |
| **PABP RRM2 (Melamed 2013)** | 0.5684 | 0.8095 | **0.8261** (AUROC 0.9216) | 接触对 < 8 Å 达 **ρ = 0.8488** (AUROC 0.9292) |
| **YAP1 WW (Araya 2012)** | 0.4598 | 0.5680 | **0.5917** (AUROC 0.8091) | 接触对 Top-10% 召回率达 **0.3721** |

---

### 实验 3：保守离线模型优化（Conservative Offline MBO）Oracle 评测

参照 Design-Bench 协议，代理集成模型**仅能看到适应度 ≤ 70% 分位数**的中低性能变体（`GB1 max_seen = 0.090`，`avGFP max_seen = 3.627`），生成 Top-30 候选后交给隐藏的真实 DMS 全景观 Oracle 评分：

| 数据集 | 优化策略 | Oracle Top-1 | Oracle Top-10 均值 | 超越训练集发现率 | OOD 失败率 | 发现的最优组合变体 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **GB1 (Olson 2014)** | 随机采样 | 0.9543 | 0.1504 | 20.0% | 60.0% | — |
| | 朴素优化 (λ = 0) | **1.6350** | 1.1453 | **86.7%** | **0.0%** | `T25M:D36M` (1.6350) |
| | **保守 LCB (λ = 0.5)** | **1.6350** | **1.1487** | **86.7%** | **0.0%** | `T25M:D36M` (1.6350) |
| **avGFP (Sarkisyan 2016)** | 随机采样 | 3.8037 | 3.6678 | 20.0% | 60.0% | — |
| | 朴素优化 (λ = 0) | **4.0080** | 3.7690 | 73.3% | **0.0%** | `S175T` (4.0080) |
| | **保守 LCB (λ = 1.0)** | **4.0080** | **3.7707** | **76.7%** | **0.0%** | `S175T` (4.0080) |

---

### 实验 4：无监督 3D GeoGAT 注意力物理可解释性富集

训练过程未提供任何催化或结合位点标签，模型自发将高注意力聚焦至**功能活性中心邻域（< 8 Å）**与**疏水折叠核心（buried core）**：

| 蛋白体系 | 功能壳层残基数 | 功能壳层 Top-20% 富集倍数 | 功能壳层 MWU p 值 | 疏水核心残基数 | 疏水核心 Top-20% 富集倍数 | 疏水核心 MWU p 值 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TEM-1 (Stiffler 2015)** | 32 | **2.02×** | **8.65 × 10<sup>-4</sup>** | 228 | 1.15× | 7.05 × 10<sup>-16</sup> |
| **UBC9 (Weile 2017)** | 11 | **1.82×** | 0.1674 | 121 | 1.32× | 5.03 × 10<sup>-13</sup> |
| **Ubiquitin (Mavor 2016)** | 27 | 1.41× | 0.2789 | 57 | 1.08× | 0.0246 |
| **GB1 (Olson 2014)** | 35 | **1.33×** | **0.0325** | 37 | **1.51×** | **7.52 × 10<sup>-7</sup>** |
| **H-Ras (Bandaru 2017)** | 28 | 1.22× | **0.0336** | 150 | 1.11× | 3.42 × 10<sup>-7</sup> |
| **avGFP (Sarkisyan 2016)** | 49 | 1.01× | 0.0848 | 166 | **1.43×** | **7.02 × 10<sup>-21</sup>** |
| **PTEN (Matreyek 2021)** | 25 | 0.80× | 0.0244 | 238 | **1.53×** | **1.04 × 10<sup>-34</sup>** |

<p align="center">
  <img src="benchmarks/results/epistasis_distance_ablation.png" alt="空间上位性距离分层消融" width="32%"/>
  <img src="benchmarks/results/mbo_oracle_comparison.png" alt="保守离线 MBO Oracle 对比" width="32%"/>
  <img src="benchmarks/results/attention_enrichment.png" alt="3D 注意力物理富集" width="32%"/>
</p>

---

### 实验 5：模块消融对比与湿实验主动学习闭环仿真

为评估少量湿实验标注介入后的适应度迭代效率，我们在 GB1 风景线上模拟 7 轮主动学习闭环（初始 15 条标注 → 每轮采样 12 条，第 7 轮共 99 条标注，5 随机种子均值）：

- **监督微调与消融增益**（5-Fold CV 适配器）：在 `GB1 (Singles)` 上相关性由零样本跃升至 **ρ = 0.7802**（AUROC **0.9150**），在 `GB1 (Epistasis 2+)` 上达 **ρ = 0.7715**（Top-10% 召回 **0.404**），在 `TEM-1` 上达 **ρ = 0.6763**（NDCG@10% **0.9541**）。
- **湿实验主动学习闭环**（第 7 轮均值）：`UCB`（Top-5 均值 **1.4165**，Top 召回率 **24.5%**）与 `Greedy`（Top 召回率 **25.5%**，命中 **10.2** 个高活变体）及 `EI`（最高适应度 **1.5838**）均比随机筛选（Top-5 均值 1.2562，召回率 10.0%，命中 4.0 个）提升超过 **2.1–2.5 倍**命中效率。

<p align="center">
  <img src="benchmarks/results/ablation_spearman.png" alt="全模块消融 Spearman 对比" width="32%"/>
  <img src="benchmarks/results/ablation_ndcg10.png" alt="全模块消融 NDCG@10 对比" width="32%"/>
  <img src="benchmarks/results/active_learning_curves.png" alt="湿实验主动学习闭环曲线" width="32%"/>
</p>

---

## 🛠️ 四、工程结构、技术栈与测试验证

### 项目目录拓扑

```text
ProtForge/
├── src/protforge/                  # 核心 Python 包（可编辑安装，CLI 入口 protforge）
│   ├── graph/protein_graph.py      # SE(3) 局部正交标架、41 维不变边 + 18 维节点几何构图
│   ├── io/                         # 序列突变解析、PDB/mmCIF 解析、AlphaFold DB REST 拉取与缓存
│   ├── models/                     # ESM-2 150M 封装、BLOSUM62 离线兜底、物理归因与主动学习
│   ├── nn/                         # GeoGATLayer、GeoEpiNet、双线性上位性头、ListMLE 排序损失与解释器
│   ├── training/                   # 多蛋白 DMS 数据加载、异方差集成训练器与不确定性校准
│   ├── design/                     # 保守 LCB-NSGA-II 与 Gibbs-MCMC 多目标优化器
│   └── web/                        # FastAPI 后端 (api.py) + 预编译前端静态资产 (static/)
├── frontend/                       # React 18 + TypeScript + Three.js + Tailwind + Framer Motion 源码
├── benchmarks/                     # ProteinGym 12 蛋白下载、LOPO/上位性/MBO/富集评测与出图脚本
├── checkpoints/                    # 预训练通用 3 成员集成权重 (geoepinet_v2_esm150m.pt)
├── configs/                        # 基准实验 YAML 配置文件
├── docs/                           # 数学架构文档 (architecture.md)、使用指南与展示素材 (assets/)
└── tests/                          # 8 套单元测试与端到端 API 集成测试
```

### 技术栈与测试覆盖

| 层级 | 核心技术与关键模块 |
| :--- | :--- |
| **深度学习与图计算** | PyTorch 2.2+ (CUDA FP16)、HuggingFace Transformers (`facebook/esm2_t30_150M_UR50D`)、纯 PyTorch 边条件 `GeoGATLayer` |
| **结构生物学与科学计算** | Biopython (PDB/mmCIF 解析、Shrake-Rupley SASA、骨架二面角)、NumPy、SciPy、Pandas、Scikit-learn |
| **Web 服务与 3D 交互** | FastAPI + Uvicorn、React 18 + TypeScript、Three.js / `@react-three/fiber` / `@react-three/drei`、Framer Motion |
| **自动化测试套件（`tests/`）** | 覆盖 SE(3) 严格旋转平移不变性与双线性排列对称性（`test_se3_invariance.py`）、结构与突变解析（`test_io.py`）、FastAPI `/api/analyze` `/api/predict` `/api/design/mbo` 异常边界与回归测试（`test_web_api.py`）、NSGA-II 与主动学习闭环（`test_nsga2_design.py`, `test_fusion_and_al.py`, `test_trainer_and_mbo.py`） |

---

## ⚡ 五、安装配置与快速上手

推荐使用 **Python 3.10–3.12**（工作台静态资源已预打包至 Python 包内，**终端用户无需安装 Node.js**）。

### 1. 克隆项目与安装环境

```bash
git clone https://github.com/qqp666/ProtForge.git
cd ProtForge
python -m venv .venv
# Windows PowerShell: .venv\Scripts\activate
source .venv/bin/activate

# 若有 NVIDIA 显卡，推荐安装 CUDA 版 PyTorch（支持 FP16 加速）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 安装 ProtForge 本体与开发测试工具
pip install -e ".[dev]"
```

> **国内网络加速提示**：首次运行涉及拉取 ESM-2 150M 权重或 ProteinGym 数据集时，可提前设置环境变量 `HF_ENDPOINT=https://hf-mirror.com`。

### 2. 一键启动 3D 液态玻璃神经工作台

```bash
protforge app --port 8000
```

浏览器访问 `http://127.0.0.1:8000` 即可使用全部 3D 交互功能。程序会自动加载 `checkpoints/geoepinet_v2_esm150m.pt` 与 ESM-2 150M；若无 GPU 或处于离线环境，也会平滑切换至内置 `BLOSUM62` + 3D 生物物理引擎运行。

### 3. 常用 CLI 命令与复现 GPU 基准实验

```bash
# 1) 自动从 AlphaFold DB 拉取结构并执行全饱和单点扫描（如泛素 UBA52: P62987）
protforge scan --uniprot P62987 --model esm2_150m --out results/ubq_scan.csv

# 2) 对局部 PDB 文件执行组合突变预测、3D 上位性与 5 维归因分析
protforge predict --pdb benchmarks/data/1pga_gb1.pdb --mutations "V39A,D40N,V39A:D40N:V54A" --model esm2_150m

# 3) 一键复现论文中的 GPU 基准评测
protforge eval-lopo --config configs/geoepinet_lopo_12proteins.yaml
protforge eval-epistasis --config configs/epistasis_extrapolation.yaml
protforge eval-mbo --config configs/conservative_mbo.yaml

# 4) 运行代码规范检查与完整单元测试
ruff check src tests benchmarks
pytest -v --cov=protforge tests/
```

---

## 🔭 六、局限性与未来工作展望

1. **当前适用范围**：现有预训练权重聚焦于单链球状蛋白的置换（substitution）突变；对于插入/缺失（indel）突变以及多链复合物界面跨链耦合，目前还需进一步扩展构图与训练数据覆盖。
2. **模型规模扩展**：当前主干采用 `ESM-2 150M` 以便在单卡 8GB 显存（如 RTX 4060）上快速推理；未来可无缝切换至 `ESM-2 650M` 或对接扩散骨架生成模型作为后验打分器。
3. **湿实验闭环对接**：后续计划在 ProtForge Studio 中开放实验室 CSV 批量上传微调入口，让用户上传一轮真实湿实验数据后即可在界面中直接微调并启动下一轮 UCB/LCB 推荐。

---

## 📄 延伸阅读、开源协议与学术引用

- 详细数学推导文档：[docs/architecture.md](docs/architecture.md)
- 工作台操作与实验复现手册：[docs/usage_guide.md](docs/usage_guide.md)
- 开源协议：[MIT License](LICENSE)
- 学术引用信息：[CITATION.cff](CITATION.cff)
