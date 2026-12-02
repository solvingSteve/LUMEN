# Space-Weighted Programming in LUMEN

## 1. Core Philosophy: Subspace Geometry vs. RAG and Fine-Tuning

In traditional AI architectures, adding domain-specific reasoning requires either:
1. **Autoregressive Fine-Tuning:** Slow, expensive, prone to catastrophic forgetting, non-deterministic.
2. **Retrieval-Augmented Generation (RAG):** Requires external vector databases, token serialization, network roundtrips, context stuffing, and prone to retrieval hallucination.

**Project LUMEN** uses **Space-Weighted Programming**:
- Domain knowledge is compiled **analytically** into fixed-dimension BF16 subspace tensors (`~24 MB`).
- Points of Understanding (PoUs) act as monosemantic geometric probes evaluated via fused `torch.bmm` and `torch.einsum` in `<2.0 ms` on NVIDIA Tensor Cores.
- Document manuals (`domain_manual.md`) are compiled into a resident **Document Subspace Bank** (`space_weighted_doc_subspace`), eliminating vector databases entirely.
- Invariants and prerequisite rules are enforced by a **5-tick Cellular Automata Lateral Inhibition Mind Loop** ($\Delta W_{\text{CA}}$).

---

## 2. Mathematical Formulation

### 2.1 Contrastive Subspace Projection
For each target PoU $p$, given:
- Positive invariant trajectories $\mathcal{T}^+_p$ (valid domain states)
- Counterfactual break trajectories $\mathcal{T}^-_p$ (invalid / violation states)

Unpooled hidden state token representations $H \in \mathbb{R}^{L \times 768}$ are extracted via `EmbeddingGemma 2` and projected into the shared metric space:

$$K = H W_k^{\top}, \quad V = H W_v^{\top}$$

Mean pooled representations for positive and negative trajectories are computed:
$$K^+ = \mathbb{E}[K^+], \quad K^- = \mathbb{E}[K^-]$$
$$V^+ = \mathbb{E}[V^+], \quad V^- = \mathbb{E}[V^-]$$

The directional invariant delta vectors are normalized on the unit sphere:
$$\Delta K_p = \frac{K^+ - K^-}{\|K^+ - K^-\|_2}, \quad \Delta V_p = \frac{V^+ - V^-}{\|V^+ - V^-\|_2}$$

### 2.2 4-Slot Gram-Schmidt Orthogonalization
Each PoU probe allocates 4 internal query vectors ($q_1, q_2, q_3, q_4 \in \mathbb{R}^{768}$) to capture:
- $q_1, q_2$: Context prerequisites and antecedent ground conditions
- $q_3$: Counterfactual boundary detection
- $q_4$: Candidate hypothesis delta verification

These query vectors are initialized along $\Delta K_p$ and orthogonalized via Gram-Schmidt:

$$q_i^{(0)} = \frac{K^+ + 0.35 \cdot i \cdot \Delta K_p}{\|K^+ + 0.35 \cdot i \cdot \Delta K_p\|_2}$$

$$q_i = \text{normalize}\left(q_i^{(0)} - \sum_{j < i} (q_i^{(0)} \cdot q_j) q_j\right)$$

Scaled by calibration gain $\gamma = 2.2$ into `bfloat16`.

### 2.3 Slot Weight Outer Product
The slot interaction tensor for each probe slot $s \in \{1, 2, 3, 4\}$ is constructed by projecting $\Delta V_p$ across a linearly spaced hidden expansion vector $h \in \mathbb{R}^{128}$ ($0.5 \dots 1.5$):

$$W_{\text{slot}}[s] = 0.45 \cdot (\Delta V_p \otimes h) \in \mathbb{R}^{768 \times 128}$$

Stored natively in `bfloat16`. 32 probe slots of $[4, 768, 128]$ comprise exactly `24.0 MB` of resident VRAM.

### 2.4 Document-to-Subspace Compilation (RAG Replacement)
A Markdown domain specification (`domain_manual.md`) is parsed into structured header sections. Each section's semantic invariant is projected into an auxiliary subspace slot:

$$\mathcal{M}_{\text{doc}}[idx] = \text{Anchor}(idx) + \mathcal{N}(0, \sigma^2)$$

Resulting in a `[32, 8, 768]` BF16 tensor resident in `domain_probes.safetensors`. At inference, zero external queries are made: token interactions are computed directly against the pre-compiled subspace.

---

## 3. Cellular Automata Lateral Inhibition Mind Loop

Domain invariants often feature strict logical dependencies (e.g., *if door is open, heating element cannot turn on*; *if pellet timer > 0, ghost threat clamp is inverted*).

LUMEN enforces this via a coupled **Cellular Automata (CA) Lattice**:

$$s^{(t+1)} = \text{clamp}\left(s^{(t)} + \Delta W_{\text{CA}} s^{(t)} - \delta, 0.0, 1.0\right)$$

Where:
- $s^{(t)} \in [0.0, 1.0]^N$: PoU activation vector at tick $t$
- $\Delta W_{\text{CA}} \in \mathbb{R}^{N \times N}$: Delta coupling matrix
  - $\Delta W_{ij} > 0$: PoU $j$ **excites** PoU $i$ (e.g., $+0.95$ interlock excites veto inhibitor)
  - $\Delta W_{ij} < 0$: PoU $j$ **inhibits** PoU $i$ (e.g., $-1.00$ power pellet flip inhibits threat clamp)
- $\delta = 0.02$: Passive dissipation / leak term preventing saturation
- Ticks: Exactly 5 discrete steps settle the lattice in `< 0.2 ms` on GPU.

---

## 4. Absorbing Markov Chain (AMC) Decision Tripwire

Cartridges define transient state checkpoints and absorbing decision sinks in `domain-landmarks.json`:
- **Transient Landmarks ($Q$):** Intermediate validation checks (e.g., `DoorLatchSensor`, `DirectionalGhostRadar`).
- **Absorbing Landmarks ($R$):** Terminal policy resolutions (e.g., `block under household policy`, `ZERO_COLLISION_ESCAPE`).

The fundamental matrix $N = (I - Q)^{-1}$ and absorption probabilities $B = N R$ provide analytical guarantees that execution will be trapped in the correct safe absorbing sink.

---

## 5. Strict Dtype and Tensor Rules

| Rule | Requirement | Reason |
| :--- | :--- | :--- |
| **BF16 Strictness** | All probe weights and slot tensors MUST be `torch.bfloat16` | Matches RTX 5090 native Tensor Core precision; prevents dynamic range overflow |
| **No FP16** | `torch.float16` is **strictly forbidden** in LUMEN cartridges | Float16 suffers from severe underflow and exponent clipping during Gram-Schmidt contractions |
| **FP32 Anchors** | Calibration statistics (`probe_mean`, `probe_std`, `anchor_mean`) are `torch.float32` | Preserves normalization stability during Z-score inference |
| **32 Slots** | Cartridges use 32 total probe slots (`num_slots = 32`) | Aligns with GPU memory warp alignment and predictable 24MB VRAM footprint |
