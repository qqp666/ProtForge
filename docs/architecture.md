# ProtForge Architecture & Mathematical Formulation

This document details the algorithmic design, biophysical modeling assumptions, and optimization procedures implemented in **ProtForge**.

---

## 1. Problem Formulation

Given a wild-type protein sequence $x = (x_1, \dots, x_L) \in \mathcal{A}^L$ ($|\mathcal{A}| = 20$) and its 3D atomic coordinates $\mathcal{S}$ (from experimental PDB/mmCIF or AlphaFold DB), a variant is defined by a set of $k \ge 1$ substitutions:

$$M = \{(i_1, w_{i_1} \to a_{i_1}), \dots, (i_k, w_{i_k} \to a_{i_k})\}, \quad i_u \neq i_v.$$

ProtForge addresses three tightly coupled computational protein engineering problems:
1. **Zero-Shot Variant Effect Prediction & Attribution**: Estimate $\Delta f(M)$ without experimental labels while decomposing the score into interpretable evolutionary and 3D biophysical mechanisms.
2. **Few-Shot Active Learning**: Given a small wet-lab dataset $\mathcal{D}_t = \{(M_n, y_n)\}_{n=1}^{N_t}$, estimate posterior fitness $\hat{\mu}(M)$ and epistemic uncertainty $\hat{\sigma}(M)$ to select the next informative batch.
3. **Multi-Objective Rational Design**: Discover non-dominated multi-point variants optimizing competing fitness, stability, developability, and synthesis-budget objectives under functional-site protection constraints.

---

## 2. GeoPLM-Fusion & 3D Spatial Epistasis

### 2.1 Evolutionary Likelihood Backbone (ESM-2)
Using a pretrained masked protein language model $P_\theta$ (ESM-2: 8M, 35M, 150M, or 650M), we compute the per-site log-likelihood ratio (LLR) for each substitution $w_i \to a_i$:

$$\Delta \ell_{\text{PLM}}(i, a) = \log P_\theta(X_i = a \mid X_{\setminus i}) - \log P_\theta(X_i = w_i \mid X_{\setminus i})$$

under `masked-marginal` scoring (or `wt-marginal` for single-pass acceleration). Outputs and final-layer residue embeddings $\mathbf{H} \in \mathbb{R}^{L \times D}$ are SHA-256 cached to disk.

### 2.2 3D Structural Microenvironment Extractor
From the 3D structure $\mathcal{S}$, ProtForge computes:
- **Solvent Accessibility & Burial**: Shrake-Rupley SASA normalized by Tien et al. (2013) MaxASA yields $\text{RSA}_i \in [0, 1]$ and burial $b_i = 1 - \text{RSA}_i$.
- **$C_\beta$ Spatial Contact Graph**: Pairwise Euclidean distances $d_{ij} = \|\mathbf{r}_i^{C_\beta} - \mathbf{r}_j^{C_\beta}\|_2$ (using ideal virtual $C_\beta$ for Glycine) and local contact degree $c_i = |\{j \neq i : d_{ij} \le 8.0\,\text{\AA}\}|$.
- **Secondary Structure Proxy**: Backbone $(\phi_i, \psi_i)$ Ramachandran basins classify each site as $\alpha$-helix (`H`), $\beta$-strand (`E`), or coil/loop (`C`) natively with zero external binaries.

For each single mutation $m = (i, w \to a)$, three physically grounded stability components are computed:
1. **Burial & Packing ($s_{\text{burial}}$)**: Penalizes bulky steric clashes ($\Delta V > 0$) and cavity formation ($\Delta V < 0$) scaled by burial $b_i$ and packing density $c_i$, plus hydrophobic-core matching.
2. **Electrostatics & Local Polarity ($s_{\text{elec}}$)**: Penalizes uncompensated buried charge desolvation ($b_i^{1.6}$) and evaluates Coulombic compatibility with the distance-weighted 3D neighbor charge field.
3. **Backbone & Secondary Structure Strain ($s_{\text{bb}}$)**: Incorporates Pace-Scholtz helix / Chou-Fasman sheet propensities and helix/strand Proline-breaker penalties.

### 2.3 Z-Score Calibrated Fusion & 3D Spatial Epistasis
Because PLM log-likelihood scales vary with model capacity and protein family, ProtForge calibrates both evolutionary and structural landscapes over the $19L$ wild-type single-mutation reference distribution:

$$z_{\text{PLM}}(m) = \frac{\Delta \ell_{\text{PLM}}(m) - \mu_{\text{PLM}}}{\sigma_{\text{PLM}}}, \qquad z_{\text{struct}}(m) = \frac{s_{\text{struct}}(m) - \mu_{\text{struct}}}{\sigma_{\text{struct}}}.$$

For a combinatorial variant $M$, the total fused prediction incorporates an explicit **3D spatial epistasis coupling term**:

$$S(M) = \sum_{m \in M} \Big(w_{\text{PLM}}\, z_{\text{PLM}}(m) + w_{\text{struct}}\, z_{\text{struct}}(m)\Big) + \lambda_{\text{epi}} \sum_{\{a,b\} \subset M} K(d_{ab}) \cdot \Phi(a, b)$$

where the smooth radial contact kernel is:

$$K(d_{ab}) = \exp\!\left(-\frac{\max(0, d_{ab} - d_0)^2}{2\sigma^2}\right) \cdot \mathbb{I}(d_{ab} \le d_{\max}), \quad d_0 = 4.5\,\text{\AA},\; \sigma = 3.0\,\text{\AA},\; d_{\max} = 12.0\,\text{\AA}.$$

The physical interaction $\Phi(a, b)$ captures:
- **Electrostatic salt-bridge rescue vs. repulsion** ($\Delta q_a \Delta q_b < 0$ vs. $> 0$),
- **Steric cavity compensation vs. core clash** ($\Delta v_a \Delta v_b < 0$ vs. $\Delta v_a, \Delta v_b > 0$),
- **Cooperative hydrophobic core collapse** ($\Delta h_a < 0, \Delta h_b < 0$ at buried contacts).

Finally, `GeoPLMFusion` partitions $S(M)$ into **5 exact additive attributions** (`evolutionary`, `burial_packing`, `electrostatics`, `backbone_strain`, `spatial_epistasis`) satisfying $\sum_{c=1}^{5} \text{attr}_c(M) = S(M)$.

---

## 3. Few-Shot Active Learning (`ProtForge-AL`)

For each variant $M$, ProtForge constructs a joint feature representation combining:
- Calibrated zero-shot scalar priors & 5-factor breakdown,
- Mean-pooled 16-dimensional 3D structural microenvironment features,
- Mutant amino acid composition vector (20-dim),
- Mean-pooled ESM-2 final-layer contextual embeddings at the mutated sites.

A regularized **Bootstrap PCA + Ridge Ensemble** ($B$ bootstrap resamples) produces posterior mean $\hat{\mu}(M)$ and epistemic uncertainty $\hat{\sigma}(M)$. Candidate batches are ranked by:
- **Upper Confidence Bound (UCB)**: $\alpha_{\text{UCB}}(M) = \hat{\mu}(M) + \beta \hat{\sigma}(M)$
- **Expected Improvement (EI)**: $\alpha_{\text{EI}}(M) = (\hat{\mu}(M) - y^*) \Phi(Z) + \hat{\sigma}(M) \phi(Z)$

---

## 4. Multi-Objective Pareto Rational Design (`ParetoDesigner`)

`ParetoDesigner` applies **NSGA-II** (fast non-dominated sorting + crowding distance elitism) over combinatorial mutant genotypes respecting protected catalytic/binding sites $\mathcal{P}$ and mutation budget $k \in [k_{\min}, k_{\max}]$. Four objectives are simultaneously maximized:

$$\mathbf{F}(M) = \Big(\; F_{\text{evo}}(M),\;\; F_{\text{struct+epi}}(M),\;\; \Delta F_{\text{dev}}(M),\;\; -|M| \;\Big)$$

where $\Delta F_{\text{dev}}(M)$ captures changes in predicted solubility index, GRAVY hydropathy balance, net charge density at pH 7.4, and 7-residue sliding-window hydrophobic aggregation patches.
