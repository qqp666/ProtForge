# ProtForge

**结构感知的蛋白质突变效应预测、3D 空间上位性建模、小样本主动学习与多目标帕累托理性设计开源框架**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/YOUR_USERNAME/ProtForge/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

[English](README.md) | [简体中文](README_zh.md)

---

## 项目简介与核心创新

纯序列蛋白质语言模型（如 **ESM-2**）虽能捕捉丰富的进化约束，但在实际蛋白质工程应用中存在四大痛点：**缺乏 3D 结构微环境感知**、**难以建模多位点非加性上位性（Epistasis）**、**黑盒预测缺乏可解释性**，以及**单目标优化忽视溶解度与合成成本权衡**。

为此，**ProtForge** 提出并工程化实现了一套集“**零样本融合预测 + 空间上位性建模 + 小样本主动学习 + 多目标帕累托设计 + 3D 交互可视化**”于一体的开源生物计算框架：

1. **`GeoPLM-Fusion` 与 3D 空间上位性引擎（可解释零样本预测）**：
   - 支持本地 PDB/mmCIF 解析或通过 UniProt ID 自动调用 **AlphaFold DB API** 拉取最新 3D 结构。
   - 原生计算 Shrake-Rupley SASA / 相对溶剂可及表面积（RSA）、$C_\beta$ 空间接触图、局部静电/疏水微环境及基于骨架 $(\phi, \psi)$ 二面角的二级结构代理。
   - 对 ESM-2 对数似然比与 3D 物理稳定性分进行 **Z-score 秩校准融合**，并针对多位点组合突变引入径向核 **3D 空间上位性耦合项**（捕捉盐桥互补、空腔填充互补与核心空间位阻冲突）。
   - 将每个预测精确分解为 **5 维可解释归因**：进化保守性、3D 埋藏与堆叠、静电与极性匹配、骨架构象张力、3D 空间上位性。
2. **`ProtForge-AL`（不确定性驱动的小样本主动学习）**：
   - 联合 ESM-2 残基表征、16 维 3D 结构描述符与零样本先验，训练正则化 **Bootstrap PCA + Ridge 集成模型**，输出预测均值与认知不确定性 $(\hat{\mu}, \hat{\sigma})$。
   - 内置 **UCB**、**EI（期望提升）** 与 **Greedy** 采集函数，支持湿实验下一轮突变体推荐及多轮闭环效率模拟。
3. **`ParetoDesigner`（基于 NSGA-II 的多目标帕累托理性设计）**：
   - 在严格锁定活性/结合关键位点（Protected Sites）和突变预算约束下，利用非支配排序遗传算法（NSGA-II）同时优化 **进化适应度**、**3D 结构稳定性与上位性**、**溶解度/可开发性** 与 **突变代价（$-k$）**，输出帕累托前沿候选变体集。
4. **CLI 命令行与交互式 3D Web 工作台**：
   - 提供完整 `protforge` CLI 与基于 **Streamlit + 3Dmol.js + Plotly** 的四页签可视化工作台，支持 3D 结构热点着色、20×L 饱和突变热图、上位性诊断与帕累托交互筛选。

---

## 系统架构

```mermaid
flowchart TB
    subgraph Input["数据与结构输入层"]
        SEQ["FASTA / 突变记法 (如 V39A:D40N)"]
        PDB["本地 PDB / mmCIF 文件"]
        AFDB["UniProt ID → AlphaFold DB API 自动拉取"]
    end

    subgraph Engine["核心算法引擎 (src/protforge/)"]
        PLM["ESM2Scorer (8M / 35M / 150M / 650M)\nMasked/WT Marginal LLR + 磁盘缓存"]
        GEO["GeometryMicroenvironment\nShrake-Rupley SASA/RSA · Cβ 接触图 · φ/ψ 二级结构"]
        FUSE["GeoPLM-Fusion + EpistasisModel\nZ-score 校准融合 · 空间上位性核 · 5 维归因"]
        AL["ProtForge-AL\nBootstrap Ridge 集成 (μ, σ) + UCB / EI"]
        OPT["ParetoDesigner (NSGA-II)\n4 目标协同优化 + 关键位点保护"]
    end

    subgraph App["应用、基准评测与可视化"]
        CLI["Typer CLI (scan / predict / design / al-sim / benchmark / app)"]
        WEB["Streamlit + 3Dmol.js 交互式 3D 工作台"]
        BENCH["ProteinGym DMS 基准评测与消融套件"]
    end

    SEQ --> PLM
    PDB --> GEO
    AFDB --> GEO
    PLM --> FUSE
    GEO --> FUSE
    PLM --> AL
    GEO --> AL
    FUSE --> OPT
    FUSE --> CLI
    AL --> CLI
    OPT --> CLI
    CLI --> WEB
    FUSE --> BENCH
    AL --> BENCH
```

---

## ProteinGym 真实实验基准与消融结果

我们在 **ProteinGym** 权威深度突变扫描（DMS）数据集上结合真实实验晶体结构（**GB1** `1PGA`、**Ubiquitin 泛素** `1UBQ`、**TEM-1 $\beta$-内酰胺酶** `1BTL`），使用 `esm2_35m`（`wt-marginal`）与 5 折交叉验证完成了系统性基线对比与消融实验：

| 数据集 | 样本数 | 评价指标 | BLOSUM62 | 纯 3D 结构 (无 PLM) | 纯 ESM-2 (35M) | GeoPLM-Fusion (全模块) | ProtForge-AL (5 折 CV) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **GB1 (Olson 2014, 单突变)** | 1,026 | Spearman $\rho$ | 0.1972 | 0.3526 | -0.0759 | 0.0656 | **0.7802** |
| | | NDCG@10% | 0.7995 | 0.7605 | 0.5911 | 0.6180 | **0.9197** |
| | | AUROC | 0.6069 | 0.7028 | 0.4536 | 0.5327 | **0.9150** |
| **GB1 (Olson 2014, 组合上位性 2+)** | 2,500 | Spearman $\rho$ | 0.2447 | 0.3601 | -0.0580 | 0.0806* | **0.7715** |
| | | NDCG@10% | 0.6045 | 0.6102 | 0.3873 | 0.4292 | **0.8601** |
| | | AUROC | 0.6226 | 0.7048 | 0.4815 | 0.5576 | **0.8937** |
| **Ubiquitin (Mavor 2016, 单突变)** | 1,196 | Spearman $\rho$ | 0.1352 | 0.2376 | 0.3469 | **0.3547** | **0.5930** |
| | | NDCG@10% | 0.8083 | 0.6978 | 0.7504 | **0.7916** | **0.8942** |
| | | AUROC | 0.5923 | 0.6353 | 0.6840 | **0.6906** | **0.8006** |
| **TEM-1 (Stiffler 2015, 单突变)** | 2,500 | Spearman $\rho$ | 0.2790 | 0.3807 | 0.5139 | **0.5629** | **0.6763** |
| | | NDCG@10% | 0.8740 | 0.7098 | 0.8351 | **0.8481** | **0.9541** |
| | | AUROC | 0.6365 | 0.6984 | 0.7603 | **0.7881** | **0.8495** |

*\*实验洞察：在 `TEM-1` 与 `Ubiquitin` 上，`GeoPLM-Fusion` 零样本融合在 Spearman $\rho$、NDCG@10% 与 AUROC 上均稳定超越纯 `ESM-2`；在 GB1 组合上位性子集（2+ 突变）上，引入 3D 空间上位性耦合项（$\rho = 0.0806$）优于简单线性加和（$\rho = 0.0792$）；而在短结合域 GB1 上小参数 PLM 零样本失效时，3D 结构物理模块仍提供强信号（$\rho = 0.3526 / 0.3601$），进一步结合联合特征的 `ProtForge-AL` 将相关性跃升至 `0.7802`。*

### 小样本主动学习闭环实验（GB1 Olson 2014）

在 800 个实验变体池中模拟 7 轮主动学习（初始 15 个 + 每轮 12 个 = 共标注 **99 个样本**，5 个随机种子平均）：

| 采集策略 | Top-5% 高活性变体召回率 (@ 99 样本) | 前 5 发现变体平均适应度 | 最高发现适应度 |
| :--- | :---: | :---: | :---: |
| 随机采样 (Random) | 0.100 | 1.2562 | 1.5531 |
| ProtForge-AL (`EI`) | 0.215 | 1.4131 | **1.5838** |
| ProtForge-AL (`UCB`) | **0.245** (**随机采样的 2.45 倍**) | **1.4165** | 1.5528 |
| ProtForge-AL (`Greedy`) | **0.255** | 1.4122 | 1.5336 |

<p align="center">
  <img src="benchmarks/results/ablation_spearman.png" alt="消融实验 Spearman 对比图" width="49%"/>
  <img src="benchmarks/results/active_learning_curves.png" alt="主动学习效率曲线" width="49%"/>
</p>

---

## 快速安装

推荐使用 **Python 3.10–3.12**：

```bash
git clone https://github.com/YOUR_USERNAME/ProtForge.git
cd ProtForge
python -m venv .venv
# Windows PowerShell: .venv\Scripts\activate
source .venv/bin/activate

# 若有 NVIDIA GPU，推荐先安装 CUDA 版 PyTorch（支持 FP16 自动加速）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 安装 ProtForge 本体、3D Web 工作台及开发测试工具
pip install -e ".[app,dev]"
```

> 国内网络提示：运行 ESM-2 或下载 ProteinGym 数据前可设置镜像环境变量 `HF_ENDPOINT=https://hf-mirror.com`；PyTorch 安装可使用南大或清华 PyPI 镜像加速。

---

## 使用说明

### 1. CLI 命令行工具

```bash
# 通过 UniProt ID 自动拉取 AlphaFold 结构并运行全序列饱和突变扫描
protforge scan --uniprot P62988 --model esm2_35m --out results/ubq_scan.csv

# 对单点或多位点组合突变进行 5 维可解释归因与 3D 空间上位性诊断
protforge predict --pdb benchmarks/data/1pga_gb1.pdb --mutations "V39A,D40N,V39A:D40N:V54A" --model esm2_35m

# 启动 NSGA-II 多目标帕累托理性设计（保护关键功能位点）
protforge design --pdb benchmarks/data/1pga_gb1.pdb --max-muts 3 --protect "27,31,43" --pop 50 --gen 25

# 一键启动交互式 3D Web 工作台
protforge app --port 8501
```

### 2. Python API 调用

```python
from protforge import (
    ESM2Scorer,
    GeoPLMFusion,
    ParetoDesigner,
    fetch_alphafold_structure,
    load_structure,
)

pdb_path = fetch_alphafold_structure("P62988")
structure = load_structure(pdb_path, name="Ubiquitin")

scorer = ESM2Scorer(model_name="esm2_35m", strategy="masked-marginal")
fusion = GeoPLMFusion(structure, scorer)

pred = fusion.predict_one("K48R:K63R", include_developability=True)
print(f"Fused Score: {pred.total_score:+.3f}")
print("5-Factor Attribution:", pred.attribution)

designer = ParetoDesigner(fusion, protected_positions=[48, 63], max_mutations=3)
design_result = designer.run(population_size=50, generations=25)
print(design_result.to_dataframe(pareto_only=True).head())
```

### 3. 复现实验与理论文档

- 交互式教程：[notebooks/01_quickstart_mutation_landscape.ipynb](notebooks/01_quickstart_mutation_landscape.ipynb) 与 [notebooks/02_ablation_and_active_learning.ipynb](notebooks/02_ablation_and_active_learning.ipynb)
- 一键复现全套基准与消融图表：`python benchmarks/run_ablation.py --model esm2_35m --strategy wt-marginal`
- 数学公式推导与详细手册：[docs/architecture.md](docs/architecture.md) 与 [docs/usage_guide.md](docs/usage_guide.md)

---

## 单元测试与代码检查

```bash
ruff check src tests app benchmarks
pytest -v --cov=protforge tests/
```

---

## 开源协议与引用

本项目采用 [MIT License](LICENSE) 开源。若在科研报告或论文中使用本项目，请参考 [CITATION.cff](CITATION.cff) 引用。
