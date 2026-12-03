# ProtForge v2.0 Architecture & Mathematical Formulation

This document describes the SE(3)-invariant 3D geometric deep learning model (**`GeoEpiNet`**), scale-invariant cross-protein training objective, physical interpretability estimators, and Conservative Offline Model-Based Optimization (**MBO**) implemented in ProtForge v2.0.

---

## 1. SE(3)-Invariant 3D Protein Graph (`src/protforge/graph/protein_graph.py`)

Given backbone atomic coordinates $(N_i, C_{\alpha,i}, C_i)$ and $C_{\beta,i}$ (with ideal virtual $C_\beta$ placement for Glycine), ProtForge constructs a local right-handed orthonormal frame $\mathbf{O}_i \in SO(3)$ per residue via Gram-Schmidt orthogonalization:

$$\mathbf{u}_i = \frac{C_i - C_{\alpha,i}}{\|C_i - C_{\alpha,i}\|_2}, \qquad \mathbf{e}_{i,2} = \text{normalize}\!\Big((N_i - C_{\alpha,i}) - \langle \mathbf{u}_i, N_i - C_{\alpha,i}\rangle \mathbf{u}_i\Big), \qquad \mathbf{O}_i = [\mathbf{u}_i,\; \mathbf{e}_{i,2},\; \mathbf{u}_i \times \mathbf{e}_{i,2}].$$

Under any global 3D rigid motion $\mathbf{x} \mapsto \mathbf{R}\mathbf{x} + \mathbf{t}$ with $\mathbf{R} \in SO(3)$, frames transform equivariantly ($\mathbf{O}_i \mapsto \mathbf{R}\mathbf{O}_i$), making all relative quantities strictly invariant:
- **41-dim Directed Edge Features** $\mathbf{e}_{i \to j}$ over $k$-NN spatial neighbors ($K=16$):
  - 16 Gaussian RBFs on $\|C_{\alpha,j} - C_{\alpha,i}\|_2 \in [2, 20]\,\text{\AA}$
  - 12 Gaussian RBFs on $\|C_{\beta,j} - C_{\beta,i}\|_2 \in [2, 16]\,\text{\AA}$
  - Local relative unit direction $\mathbf{O}_i^\top \frac{C_{\alpha,j} - C_{\alpha,i}}{\|C_{\alpha,j} - C_{\alpha,i}\|_2} \in \mathbb{R}^3$
  - Canonical unit quaternion $\mathbf{q}_{ij} \in \mathbb{R}^4$ ($q_w \ge 0$) extracted from $\mathbf{O}_i^\top \mathbf{O}_j$
  - 6-dim signed sinusoidal + log-distance encoding of sequence separation $(j - i)$
- **18-dim Invariant Node Geometry** $\mathbf{v}_i^{\text{geo}}$:
  - $\sin/\cos(\phi_i, \psi_i, \omega_i)$ backbone dihedrals (6), Shrake-Rupley RSA / burial / normalized contact degree (3), 3-state secondary structure one-hot (3), local $C_\beta$ vector $\mathbf{O}_i^\top(C_{\beta,i} - C_{\alpha,i})$ (3), normalized B-factor/pLDDT and sinusoidal sequence position (3).

---

## 2. `GeoEpiNet` Cross-Modal Geometric Graph Attention (`src/protforge/nn/`)

1. **Cross-Modal Node Projection & 3-Layer `GeoGATLayer`**:
   Concatenated ESM-2 (`150M`, `masked-marginal`) contextual embeddings $\mathbf{h}_i^{\text{ESM}}$ and $\mathbf{v}_i^{\text{geo}}$ are projected to $\mathbf{z}_i^{(0)} \in \mathbb{R}^{128}$ and refined through 3 Pre-LayerNorm edge-conditioned multi-head graph attention layers ($H=4$ heads) with residual SiLU FFN and edge updates, yielding residue embeddings $\mathbf{z}_i^{(L)}$ and spatial attention maps $\alpha_{ij}^{(h)}$.
2. **Gated Residual Main Effect Head**:
   For each substitution $m = (i, w \to a)$, a mutation vector $\mathbf{u}_m = \text{MLP}([\mathbf{z}_i^{(L)} \,\|\, \mathbf{E}_a - \mathbf{E}_w \,\|\, \mathbf{E}_a \odot \mathbf{E}_w \,\|\, \Delta\ell_{\text{ESM}}(m)])$ predicts structural corrections anchored on the zero-shot PLM prior:
   $$y_{\text{main}}(m) = \gamma \cdot \Delta\ell_{\text{ESM}}(m) + \text{MLP}_{\text{main}}(\mathbf{u}_m).$$
3. **Permutation-Invariant Distance-Gated Bilinear Epistasis Head**:
   For combinatorial variants $M$ ($|M| \ge 2$), each unordered pair $\{a, b\} \subset M$ receives symmetrized edge features $\mathbf{e}_{ab}^{\text{sym}} = \frac{1}{2}(\mathbf{e}_{a\to b} + \mathbf{e}_{b\to a})$ and strictly symmetric bilinear interactions:
   $$\Delta y_{\text{epi}}(a, b) = \sigma(\text{MLP}_{\text{gate}}(\mathbf{e}_{ab}^{\text{sym}})) \cdot \text{MLP}_{\text{epi}}([\mathbf{u}_a \odot \mathbf{u}_b \,\|\, \mathbf{u}_a + \mathbf{u}_b \,\|\, \mathbf{e}_{ab}^{\text{sym}}])$$
   with a zero-initialized output layer so additive priors remain intact at epoch 0.

---

## 3. Scale-Invariant Cross-Protein Ranking & Deep Ensemble Uncertainty

Because experimental DMS fitness scales differ arbitrarily across proteins, `CompositeRankingLoss` combines:
- **ListMLE Loss** over full assay mini-batches ($B=768$) maximizing Plackett-Luce permutation likelihood,
- **Pairwise Softplus Margin Loss**, and
- **Within-Assay Z-Scored Heteroscedastic Huber NLL** supervising $\log \hat{\sigma}^2_{\text{ale}}(M)$.

Training $E$ independent ensemble members yields total predictive uncertainty $\hat{\sigma}_{\text{total}}(M) = \sqrt{\hat{\sigma}^2_{\text{epistemic}}(M) + \hat{\sigma}^2_{\text{aleatoric}}(M)}$.

---

## 4. Conservative Offline MBO (`src/protforge/design/mbo.py`)

To avoid surrogate exploitation in out-of-distribution sequence space, `ConservativeMBODesigner` replaces naive mean maximization with the Lower Confidence Bound objective $\text{LCB}(M) = \hat{\mu}(M) - \lambda\hat{\sigma}(M)$ inside multi-objective NSGA-II (optimizing LCB fitness, learned epistasis, $\Delta$ developability, and $-|M|$) and Gibbs-MCMC samplers while strictly protecting user-specified functional positions.
