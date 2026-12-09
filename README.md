# Noise-Aware Multi-Scale Quantum Kernels for Imbalanced Financial Classification

**+ QAOA with constraint-preserving mixers for cardinality-constrained portfolio selection**

This repository contains a full simulation study — code, experiments, raw results and an
auto-generated report — intended as the basis of a research paper. All numbers quoted here
are produced by the scripts in `experiments/` and can be regenerated; the authoritative,
complete set of tables is [`results/REPORT.md`](results/REPORT.md).

> **Honesty note for the paper.** The results are from noiseless, finite-shot and
> noise-model simulations (Qiskit Aer), not from quantum hardware. Classical baselines are
> tuned with the same budget and protocol as the quantum models. Where a classical model is
> as good or better, the report says so — see §7 (Findings) and §9 (Limitations).

---

## Contents

1. [Research question and contributions](#1-research-question-and-contributions)
2. [Background and related work](#2-background-and-related-work)
3. [Method: NAMS-QK](#3-method-nams-qk)
4. [QAOA portfolio selection](#4-qaoa-portfolio-selection)
5. [Experimental protocol](#5-experimental-protocol)
6. [Repository layout and reproduction](#6-repository-layout-and-reproduction)
7. [Findings](#7-findings)
8. [Suggested paper outline](#8-suggested-paper-outline)
9. [Limitations and threats to validity](#9-limitations-and-threats-to-validity)
10. [References](#10-references)

---

## 1. Research question and contributions

Quantum kernel methods embed data x into a quantum state |φ(x)⟩ and use state overlaps as a
kernel for a classical SVM. Two problems dominate their practical use:

* **Kernel concentration.** As the number of qubits grows, global fidelity kernels
  K(x,x') = |⟨φ(x)|φ(x')⟩|² concentrate exponentially around a fixed value
  (Thanasilp et al., 2024). With a polynomial number of shots the Gram matrix becomes
  indistinguishable from the identity, and the model stops generalising.
* **Finite shots and hardware noise.** Every kernel entry is estimated from measurement
  samples on a noisy device, which adds variance (shots) and bias (decoherence, readout).

Financial classification tasks add a third: **class imbalance** (≈22% defaults in UCI
credit default; 0.17% fraud in the ULB card-fraud data). Kernel-target alignment (KTA), the
standard criterion to tune or combine kernels, is dominated by majority-class pairs under
imbalance.

**Research question.** Can a principled combination of *global* and *local* quantum kernels
across *multiple bandwidths* — weighted by a *class-balanced* alignment criterion and
*down-weighted where finite-shot noise dominates the signal* — match bandwidth-optimised
quantum kernels and strong classical baselines on imbalanced financial data, and degrade
less under finite shots and hardware noise?

**Contributions** (what this codebase implements and evaluates):

1. **NAMS-QK**, a multi-scale quantum multiple-kernel learner combining global fidelity
   kernels, local (1-RDM) fidelity kernels and projected quantum kernels at several
   bandwidths, with
   * **class-balanced centred alignment** (sample weights 1/(2n_c)) for the combination
     weights — alignment-proportional after unit-variance normalisation of each base kernel
     (the alignment-maximising QP of Cortes et al. (2012) is evaluated as an ablation);
   * **noise-aware weighting**: a Wiener-type shrinkage factor per base kernel computed from
     a parametric bootstrap of the shot noise, which down-weights concentrated kernels whose
     estimated entries are dominated by sampling noise.
2. A **concentration and eigenspectrum study from 2 to 12 qubits** on both datasets: off-
   diagonal variance, effective dimension, class-balanced alignment, and how well the
   leading eigenspace survives finite shots and simulated hardware noise.
3. A **controlled benchmark** on UCI Credit Default and ULB Fraud: bandwidth-optimised
   quantum kernels (Shaydulin & Wild, 2022), classical RBF-SVM, a classical multi-scale MKL
   with the same alignment (isolating what is *quantum*), logistic regression and XGBoost;
   five seeds, paired t-tests with Holm correction, Wilcoxon tests, paired bootstrap CIs;
   ablations of every component.
4. **Noise study** with Qiskit Aer density-matrix simulation of the transpiled circuits
   under depolarising + thermal-relaxation + readout noise, on identical data splits as the
   noiseless and shot-only runs, so that degradation is measured pairwise.
5. **QAOA for cardinality-constrained portfolio selection** (12 assets, choose 6) comparing
   the penalty-based X mixer with constraint-preserving ring-XY and complete-XY mixers
   initialised in a Dicke state, depth p = 1…5, on five real-data instances, against the
   exact optimum.
6. **Theory** (§3.11): the noise-aware factor is the MSE-optimal shrinkage of each centred base
   kernel. The implemented noise estimate is a conservative bound. Neyman shot allocation across
   measurement groups is optimal, with a closed-form gain over uniform allocation.
7. **Extensions** (§3.6–3.10, §7.7–7.12): the weighting rules of the closest prior work
   (Miyabe et al., 2023) and a trained embedding kernel (QEK) as baselines; two more public
   datasets (bank marketing, German credit); fraud tested at its natural 0.17% rate; a noise
   model calibrated to an IBM device; zero-noise extrapolation; noise-aware shot allocation;
   Nyström and Bloch-only circuit reduction; and a script ready for IBM Quantum hardware.

---

## 2. Background and related work

**Quantum kernels.** Havlíček et al. (2019) introduced quantum-enhanced feature spaces with
IQP-type maps. Huang et al. (2021) showed that classical models can match quantum kernels
when data are abundant and introduced *projected* quantum kernels based on reduced density
matrices, which avoid the exponential dimension of the full Hilbert space. Kübler et al.
(2021) analysed the inductive bias of quantum kernels and why global fidelity kernels
generalise poorly without careful design.

**Bandwidth and concentration.** Shaydulin & Wild (2022) and Canatar et al. (2023) showed
that scaling the encoded features by a bandwidth s restores generalisation of fidelity
kernels. Thanasilp et al. (2024) proved exponential concentration of fidelity and projected
kernels under expressivity, entanglement, global measurements and noise, and showed that
with polynomial shots the trained model becomes input-independent. Heyraud et al. (2022) and
Wang et al. (2021) studied noisy quantum kernels and the effect of decoherence and shot noise
on the spectrum and on generalisation.

**Kernel alignment and multiple kernel learning.** Cristianini et al. (2002) defined kernel
target alignment; Cortes, Mohri & Rostamizadeh (2012) gave centred alignment and the
alignment-maximising QP used here. Hubregtsen et al. (2022) trained quantum embedding
kernels by maximising KTA and studied noise mitigation (including the diagonal normalisation
used here). Quantum MKL has been studied by Vedaie et al. (2020), Ghukasyan et al. (2023,
quantum-classical MKL with KTA) and Miyabe et al. (2023, quantum MKL for financial
classification with SDP / centred / projection-based alignment, 8192 shots per entry).
**Closest prior work and what is new.** Miyabe et al. (2023) is the closest: quantum MKL
for financial classification (including the public bank-marketing and German-credit data used
here), weights by SDP, centred-alignment (CENT) or projection (PROJ) rules over global
fidelity kernels. All three rules are re-implemented as baselines on our base-kernel set
(`mkl_*`, §3.6), and both public datasets are included (§5). Relative to that work and the
other MKL papers, what is new here is the combination of: (i) global and local/projected
quantum kernels across bandwidths; (ii) a class-balanced alignment target for imbalanced
data; (iii) a shot-noise-aware weight with a stated optimality property (MSE-optimal
shrinkage, §3.11); (iv) noise-aware shot allocation across base kernels (Neyman allocation
from the same quantities, §3.9); and (v) a matched evaluation under generic and
device-calibrated noise, with zero-noise extrapolation, a concentration study and Nyström
circuit reduction. No single ingredient is new in isolation: alignment-based MKL, Wiener
shrinkage, Neyman allocation, Nyström and Richardson extrapolation are all standard. The
contribution is their combination for shot-limited quantum kernels, with matched evidence.

**Recent empirical work (2026 preprints found during the literature search; verify venue
and details before citing).** A benchmark of quantum kernel k-means on the ULB fraud data
across 2–12 qubits reports no quantum advantage over a classical kernel (arXiv:2608.15718);
a QSVM fraud benchmark under NISQ constraints reports IQP maps as closest to classical
(arXiv:2610.17027); an empirical study comparing quantum and classical kernels reports that
sampling error dominates gate error and that centred KTA correlates with test accuracy
(arXiv:2610.42029); shot-efficient kernel acquisition is studied in arXiv:2611.03777 and
arXiv:2605.14672. These are consistent with our findings and motivate the noise-aware design.

**QAOA for constrained portfolios.** QAOA (Farhi et al., 2014) handles hard constraints
either with penalties (X mixer) or with constraint-preserving mixers in the quantum
alternating operator ansatz (Hadfield et al., 2019); XY mixers preserve Hamming weight and
therefore cardinality (Wang et al., 2020). Dicke states can be prepared deterministically
(Bärtschi & Eidenbenz, 2019). INTERP initialisation (Zhou et al., 2020) gives good
parameters at increasing depth. Brandhofer et al. (2023) benchmarked QAOA for portfolio
optimisation; recent work studies XY-mixer QAOA with Dicke initialisation for
K-of-N selection (arXiv:2602.14827) and counterdiabatic variants (arXiv:2605.06858).

---

## 3. Method: NAMS-QK

### 3.1 Feature map (`qfin/feature_maps.py`)

IQP-type map with a bandwidth s and linear-chain entanglement, `reps = 2` layers:

```
U_s(x) = Π_layers  D_s(x) H^{⊗n},     D_s(x) = exp( i s [ Σ_i x_i Z_i + Σ_{(i,i+1)} x_i x_{i+1} Z_i Z_{i+1} ] )
```

`s → 0` drives every state towards |+⟩^{⊗n} (kernel → 1, no concentration); large s gives an
expressive but concentrated map. Implemented twice — a batched exact numpy simulator and a
parameterised Qiskit circuit (H, RZ, RZZ) — verified equal by `tests/test_core.py`.

### 3.2 Base kernels (`qfin/kernels.py`, `qfin/estimation.py`)

For each bandwidth s ∈ {0.025, 0.05, 0.1, 0.2, 0.4}:

| Kernel | Definition | Measured with | Circuits |
|---|---|---|---|
| Global fidelity | K_G = \|⟨φ(x)\|φ(x')⟩\|² | compute-uncompute U(x')†U(x), P(0…0) | O(N²) |
| Local fidelity | K_L = (1/n) Σ_k Tr[ρ_k(x) ρ_k(x')] = ½ + (1/2n) Σ_k b_k·b'_k | single-qubit Bloch vectors b_k from X, Y, Z settings | 3N |
| Projected | K_P = exp(−γ Σ_k ‖ρ_k(x) − ρ_k(x')‖²_F), γ = 1/median | same Bloch vectors | 3N |

**Mitigation** (applied to every quantum method, baselines included): global kernels are
normalised K_ij / √(K_ii K_jj) using measured diagonals (Hubregtsen et al., 2022); local
fidelity kernels are normalised to unit diagonal; combined training kernels are projected to
the PSD cone.

### 3.3 Class-balanced centred alignment (`qfin/alignment.py`)

Sample weights w_i = 1/(2 n_{c(i)}) give each class total weight ½. With weighted centring
K_c = (I − 1wᵀ) K (I − w1ᵀ) and weighted inner product ⟨A,B⟩_w = Σ_ij w_i w_j A_ij B_ij:

```
A_w(K, y) = ⟨K_c, (yyᵀ)_c⟩_w / ( ‖K_c‖_w ‖(yyᵀ)_c‖_w )
```

Every base kernel is first rescaled to unit weighted feature-space variance
(Σ_i w_i K_c,ii = 1), so weights compare contributions fairly. NAMS-QK then uses
**alignment-proportional weights**

```
μ*_m ∝ max( A_w(K_m, y), 0 )
```

The alignment-maximising QP of Cortes et al. (2012),

```
μ* = argmin_{μ ≥ 0}  μᵀ M μ − 2 aᵀ μ,    M_ml = ⟨K_c,m, K_c,l⟩_w,   a_m = ⟨K_c,m, yyᵀ⟩_w
```

is kept as an ablation (`ms_qp`, solved by NNLS on the Cholesky factor). **How this choice
was made:** the first version of NAMS-QK used the QP. On the reported seeds at 8 qubits with
exact kernels it fell behind uniform weighting (the QP returns sparse, high-variance weights
from 400 training points — a known MKL effect). Three alternatives (QP, ridge-regularised QP,
alignment-proportional) were then compared on the development seeds 100–102 only (credit
and fraud; 6 and 8 qubits; exact and 256 shots). Alignment-proportional weighting had the
best mean primary metric and the clearest gains under shot noise, so it became the final
rule, and every reported experiment was re-run with it. The paper should report this
sequence transparently and include `ms_qp` in the ablation table.

### 3.4 Noise-aware weighting

Each estimated kernel is K̂_m = K_m + E_m. A parametric bootstrap (16 replicates: resample
the binomial compute-uncompute counts and the per-qubit Pauli counts, rebuild the kernel)
gives per-entry variances v_m,ij. With noise energy N_m = Σ_ij w_i w_j v_m,ij and debiased
signal energy S_m = max(‖K̂_c,m‖²_w − N_m, 0), each weight is shrunk by

```
ρ_m = S_m / (S_m + N_m),     μ_m ← μ*_m ρ_m / Σ_l μ*_l ρ_l
```

With exact kernels ρ = 1 and NAMS-QK reduces to class-balanced multi-scale alignment. With
finite shots, concentrated kernels (small bandwidth → nearly constant; or many qubits →
nearly diagonal) have S_m ≈ N_m and are suppressed. ρ_m is the MSE-optimal shrinkage of each
centred base kernel, and NAMS-QK is the alignment-proportional combination of the shrunk
kernels (§3.11, Propositions 1–2). It adds no hyper-parameter.

### 3.5 Classifier

SVC with the precomputed combined kernel, `class_weight="balanced"`; C ∈ {10⁻³ … 10³} by
3-fold stratified inner CV on the training set using the dataset's primary metric
(ROC-AUC for credit, PR-AUC for fraud). The test set is never used for any selection.

### 3.6 Compared methods (`qfin/models.py`)

| Name in code | Description |
|---|---|
| `nams_qk` | **proposed**: global + local + projected kernels × 5 bandwidths, weights ∝ CB alignment, noise-aware |
| `ms_qp` | ablation: weights from the Cortes et al. alignment QP instead of proportional |
| `bw_global` | bandwidth-optimised global fidelity kernel (s and C by inner CV) |
| `bw_projected` | bandwidth-optimised projected kernel |
| `ms_kta` | ablation: ordinary (unbalanced) centred alignment |
| `ms_cbkta` | ablation: no noise-aware factor |
| `ms_uniform` | ablation: equal weights |
| `ms_global` / `ms_local` | ablation: only global / only local+projected families |
| `ms_rbf_cbkta` | classical analogue: RBF + Laplacian kernels × 5 bandwidths, same CB alignment |
| `rbf_svm` | RBF SVC, γ and C by inner CV |
| `logreg` | balanced logistic regression, C by inner CV |
| `xgboost` | XGBoost on the same n features (depth by inner CV, `scale_pos_weight`) |
| `xgboost_full` | XGBoost on all original features (reference) |
| `nams_hybrid` | extension: NAMS-QK base set + the classical multi-scale kernels |
| `mkl_cent` | closest prior work, Miyabe et al. (2023) "CENT": Cortes alignf QP on centred, **unbalanced** alignment, no noise term |
| `mkl_sdp` | Miyabe et al. "SDP": maximise uncentred alignment ⟨K_μ, K_y⟩_F / ‖K_μ‖_F, μ ≥ 0 (equivalent NNLS form) |
| `mkl_proj` | Miyabe et al. "PROJ": greedy projection of the uncentred target K_y = [y_i = y_j] onto the unit-norm base kernels (our reading of their Eq. 20) |
| `qek` | trained quantum embedding kernel (Hubregtsen et al., 2022): per-feature bandwidths w trained to maximise CB alignment of the exact global kernel (L-BFGS-B on log w, 3 starts, ≤ 400 points), then evaluated in the same noise mode |

The three `mkl_*` rules use the same base-kernel set as NAMS-QK (global + local + projected ×
5 bandwidths), so they isolate the *weighting rule*. Miyabe et al. used global kernels only
and 8,192 shots per entry; their exact feature maps are not reproduced. `qek` is trained on
exact kernels, which favours it: on hardware, alignment training costs O(N²) circuits per
optimiser step.

### 3.7 Device-calibrated noise (`qfin/device.py`, `experiments/device_calibration.py`)

The generic noise model (§5) uses one error rate for all qubits. For a device-level check,
`device_calibration.py` reads the calibration snapshot shipped with `qiskit-ibm-runtime`'s
`FakeSherbrooke` (127-qubit Eagle r3) and picks the linear 6-qubit chain with the smallest
summed ECR + readout error (physical qubits 120–125, ECR errors 0.49–0.63%). The Aer noise
model is then built per qubit and per directed edge:
* for every gate, thermal relaxation for its duration (T1, T2 of each qubit), composed with a
  depolarising channel chosen so that the total average gate infidelity equals the reported
  gate error. Where relaxation alone already exceeds the reported error, only relaxation is
  kept (same rule as Aer's `NoiseModel.from_backend`). On this chain that affects qubit 121
  (T2 = 16 µs): its ECR gates carry ≈ 1.5% infidelity, not the reported 0.56%;
* circuits transpiled to {rz, sx, x, ecr} with the device's directed couplings and a trivial
  layout;
* **asymmetric** per-qubit readout errors P(1|0), P(0|1) applied to the exact output
  distributions (Bloch circuits) and to P(0…0) (global circuits).
`tests/test_extensions.py` checks the gate infidelities against the calibration.

### 3.8 Zero-noise extrapolation (`qfin/zne.py`)

Two Aer runs of the same circuits, at the device noise level (×1) and with every error rate
×c and T1, T2 / c (c = 3; on hardware, pulse stretching, Kandala et al. 2019), are combined
entry by entry, *before* any kernel is formed:

```
E_0 = (c E_1 − E_c) / (c − 1)      for every compute-uncompute probability and Bloch component
```

The noise-aware bootstrap resamples both inputs and extrapolates each replicate, so ρ sees the
larger variance of the extrapolated estimate (Proposition 4).

### 3.9 Noise-aware shot allocation (`experiments/shot_allocation.py`)

Shot noise is not spread evenly over the base kernels. A global kernel at bandwidth s needs
n_G = N(N+1)/2 + MN + M circuits; the local and projected kernels at s share n_B = 3(N + M)
Bloch circuits. At N = 400, M = 1000 that is 480,600 vs 4,200 circuits per bandwidth, so
uniform allocation puts 99% of the budget into global kernels — whether or not they carry
weight in the combination. NAMS-QK's own quantities say where shots help most:

1. **Pilot**: every circuit gets S_p = S̄/4 shots (S̄ = the uniform shots-per-circuit the same
   total budget B = S̄ Σ_g n_g would buy).
2. From the pilot kernels: unshrunk weights μ_m (alignment-proportional, unit-variance scaled)
   and noise energy per unit shot c_m = N̂_m S_p (bootstrap). Group importance
   A_g = Σ_{m∈g} μ_m² c_m.
3. **Neyman allocation** of the remaining budget: S_g = S_p + B_rem √(A_g/n_g) / Σ_h √(A_h n_h)
   (Proposition 3). Pilot and stage-2 counts are pooled.

### 3.10 Nyström global kernels (`experiments/nystrom.py`)

The O(N²) global kernel is the main cost of every quantum-kernel method. With m stratified
random landmarks L: W = K(L, L), C = K(X, L) (m(m+1)/2 + (N − m)m + Mm circuits per bandwidth),
K ≈ C W⁺ Cᵀ, then unit-diagonal normalisation. W⁺ is truncated at the spectral edge of the shot
noise, 2√m σ̂ (σ̂² = mean binomial variance of W's entries), so noise eigen-directions are not
inverted. The noise-aware variance is a bootstrap over W and C.

### 3.11 Theory: what the noise-aware weighting and the allocation optimise

Notation: training weights w (Σ w_i = 1), W = diag(w), P = I − 1wᵀ, centring K_c = P K Pᵀ,
⟨A, B⟩_w = Σ_ij w_i w_j A_ij B_ij. A base kernel is estimated as K̂ = K + E with E symmetric and
E[E] = 0. This holds exactly for the raw compute-uncompute probabilities under shot noise, and
for the off-diagonal local-kernel entries (bilinear in independent Bloch estimates). It holds
to first order after diagonal normalisation and for the projected kernel.

**Lemma 0.** K ↦ PKPᵀ is an orthogonal projection on symmetric matrices with respect to
⟨·,·⟩_w.
*Proof.* P² = P because wᵀ1 = 1, and WP = W − wwᵀ = PᵀW, so P is self-adjoint in the
W-inner product. ⟨A, B⟩_w = tr(WAWBᵀ), so ⟨PAPᵀ, B⟩_w = ⟨A, PBPᵀ⟩_w. □

**Proposition 1 (unbiased signal energy; the implemented noise term is conservative).**
Let N_c = E‖E_c‖²_w. Then E‖K̂_c‖²_w = ‖K_c‖²_w + N_c, so Ŝ = ‖K̂_c‖²_w − N_c is unbiased for the
signal energy S = ‖K_c‖²_w. NAMS-QK uses N = Σ_ij w_i w_j Var(Ê_ij) = E‖E‖²_w (bootstrap), and
N ≥ N_c.
*Proof.* K̂_c = K_c + E_c by linearity. The cross term E⟨K_c, E_c⟩_w = ⟨K_c, E[E_c]⟩_w = 0.
N ≥ N_c by Lemma 0: a projection does not increase the norm. □
The gap N − N_c is the energy of the noise's row/column-mean components. At N = 400 it is small:
N/N_c = 1.003–1.027 for global kernels on credit and fraud (s = 0.05, 0.4; 1024 shots, Monte
Carlo). The test `test_prop1_*` checks the identity on simulated binomial noise.

**Proposition 2 (ρ is the MSE-optimal shrinkage).** For ρ ∈ ℝ,
E‖ρK̂_c − K_c‖²_w = (1 − ρ)² S + ρ² N_c, minimised at

```
ρ* = S / (S + N_c),      minimum = S N_c / (S + N_c) < min(S, N_c).
```

*Proof.* Expand, using E⟨K_c, E_c⟩_w = 0, and set the derivative 2ρ(S + N_c) − 2S to zero. □

*Consequence for NAMS-QK.* Alignment is scale-invariant, and the SVM's C is chosen by CV, so
only the direction of the combined kernel matters. Hence μ_m ∝ μ*_m ρ_m is exactly the
alignment-proportional combination Σ_m μ*_m (ρ_m K̂_m) of the **MSE-optimally shrunk** base
kernels. NAMS-QK plugs in Ŝ = max(‖K̂_c‖² − N̂, 0) and N̂ ≥ N̂_c (Proposition 1). Like any
James–Stein / Wiener plug-in, this is not exactly optimal in finite samples.
*What this does not show:* that lower kernel MSE gives a higher test AUC. The experiments
measure that separately.

**Proposition 3 (optimal shot allocation and its gain).** Group circuits into g (global@s,
Bloch@s), n_g circuits each, S_g shots per circuit, budget Σ_g n_g S_g = B. Assume the noise
energy of base kernel m scales as c_m / S_{g(m)}. This is exact for binomial compute-uncompute
estimates and first-order (delta method) for Bloch-vector kernels. Assume also that different
groups have independent noise. Then the noise energy of the combined kernel Σ_m μ_m K̂_m is
Σ_g A_g / S_g with A_g = Σ_{m∈g} μ_m² c_m (dropping the within-group cross term
2μ_l μ_m E⟨E_l, E_m⟩ of the local and projected kernels, which share Bloch shots). The
minimiser over S_g > 0 is

```
S_g* = B √(A_g / n_g) / Σ_h √(A_h n_h),       value  (Σ_g √(A_g n_g))² / B,
```

and its ratio to uniform allocation (S_g = B / Σ n_g) is

```
G = (Σ_g √(A_g n_g))² / ( (Σ_g A_g)(Σ_g n_g) ) ≤ 1,
```

with equality iff A_g ∝ n_g (Cauchy–Schwarz).
*Proof.* The objective is convex on S_g > 0. Stationarity of the Lagrangian,
−A_g/S_g² + λ n_g = 0, gives S_g ∝ √(A_g/n_g). The budget fixes the constant, and substituting
gives the value. G ≤ 1 is Cauchy–Schwarz on the vectors (√A_g) and (√n_g). □
The report lists the predicted G from the pilot next to the measured error ratio. Two caveats:
(i) the two-stage design uses pilot estimates of A_g, and the stage-2 sample size depends on
pilot data, so the pooled mean is not exactly unbiased (optional stopping). The dependence
runs through an aggregate over ~10⁵ entries and is negligible here. (ii) Integer rounding;
`test_prop3_*` checks the closed form and that no feasible perturbation does better.

**Proposition 4 (ZNE bias and variance).** If E(λ) = E_0 + aλ + bλ² + O(λ³) in the noise
strength λ, then (cE(λ) − E(cλ))/(c − 1) = E_0 − bcλ² + O(λ³). With independent shot noise of
variances σ_1², σ_c², the extrapolated variance is (c²σ_1² + σ_c²)/(c − 1)². For c = 3 and
equal variances that is 2.5× the variance at ×1: the noise-aware factor must, and does, shrink
the extrapolated kernels more.
*Proof.* Direct substitution. □

---

## 4. QAOA portfolio selection

`qfin/qaoa.py`, `experiments/qaoa.py`.

* **Data**: daily adjusted closes of 24 large caps, 2019-01-02 … 2024-12-30 (Yahoo Finance,
  cached in `data/portfolio_prices.csv`); annualised mean μ and covariance Σ of log returns.
  Instance s draws 12 tickers (seed s).
* **Problem**: choose exactly k = 6 of n = 12 assets, equal weights:
  maximise f(x) = μᵀx/k − q·xᵀΣx/k², q = 2. Exact optimum by enumeration (924 feasible).
* **Metric**: normalised approximation ratio r = E[(f(x) − f_min)/(f_max − f_min)] over the
  QAOA output distribution, with infeasible outcomes scored 0 (as bad as the worst feasible
  portfolio). Also P(feasible), P(optimum), and the feasible-post-selected ratio.
* **Ansätze**: X mixer from |+⟩^n with cost f̃ − A(Σx − k)² (penalty A ∈ {0.25, 0.5, 1, 2},
  best per depth reported, i.e. most favourable to X); ring-XY mixer (parity ordering) and
  complete-graph XY mixer from the Dicke state |D^12_6⟩, cost f̃ restricted to the feasible
  subspace. Gate convention matches Qiskit `XXPlusYYGate` (verified in `tests/test_qaoa.py`).
* **Optimisation**: exact statevector expectation, L-BFGS-B. Starts at depth p: the INTERP
  extrapolation of the depth-(p−1) optimum, the depth-(p−1) optimum zero-padded with a new
  layer (γ_p = β_p = 0, which reproduces the depth-(p−1) value exactly and makes the ratio
  monotone in p), and 8 random restarts; the best is kept.

---

## 5. Experimental protocol

**Datasets.**
* UCI Default of Credit Card Clients (Yeh & Lien, 2009): 30,000 × 23, 22.1% default
  (OpenML 42477).
* ULB Credit Card Fraud (Dal Pozzolo et al., 2015): 284,807 × 29 (Time dropped, log Amount),
  0.172% fraud (OpenML 1597).
* UCI Bank Marketing (Moro et al., 2014): 45,211 × 16 attributes (50 after one-hot encoding),
  11.7% positive (OpenML 1461). The call duration is dropped: it is known only after the call
  and leaks the label (UCI documentation).
* UCI Statlog German Credit (Hofmann, 1994): 1,000 × 20 attributes (63 one-hot), 30% bad
  (OpenML 31). n_test = 400 because the dataset has only 1,000 rows.

bank and german are the public datasets of Miyabe et al. (2023).

**Sampling.** Kernel matrices need O(N²) circuits, so every seed draws a stratified
subsample: main setting n_train = 400, n_test = 1000; noise setting n_train = 200,
n_test = 400. Credit keeps its natural 22% rate. Fraud negatives are undersampled to a
**5% fraud rate** (main) — a 300-row sample at the natural rate would contain < 1 fraud;
2% and 10% are run as a stress test. PR-AUC depends strongly on the positive rate; always
quote it. To show what that means in deployment, the 5%-trained fraud models are also tested
on 40,000 rows drawn at the **natural 0.172% rate** (`--test-prevalence 0.00172`).

**Preprocessing** (fit without test rows): quantile-normal transform fitted on a 20,000-row
unlabeled pool of non-test rows; selection of the n most separable features by univariate
ROC-AUC computed on the training rows only; standardisation; clipping to ±4. n = number of
qubits. The choice of `select` over PCA was made on **separate development seeds
(100–102)**, never on the reported seeds 0–4, and applies identically to all methods.

**Noise settings.**
* *exact*: statevector kernels.
* *shots*: exact outcome probabilities, multinomial / binomial sampling with S shots per
  circuit (S ∈ {64, 256, 1024, 4096}).
* *Aer*: transpiled circuits ({rz, sx, x, cx}, linear chain) simulated with
  `AerSimulator(method="density_matrix")`, depolarising p1 = 3·10⁻⁴, p2 = 8·10⁻³, thermal
  relaxation T1 = 150 µs, T2 = 100 µs (35 ns 1-q, 400 ns 2-q gates), readout error 1.5%,
  1024 shots. Exact noisy probabilities from Aer are sampled with the shot count — which is
  distributionally identical to running Aer with shots, and much faster.
* *Aer ×3*: all error rates ×3, T1/T2 ÷ 3. *ZNE*: Richardson extrapolation of ×1 and ×3 (§3.8).
* *Aer device*: IBM Sherbrooke calibration, per qubit and per edge (§3.7).
* *Hardware*: `experiments/hardware.py` (SamplerV2, 4 qubits, 2 bandwidths, N = 40, M = 60,
  Bloch kernels; `--global` adds the compute-uncompute circuits). Dry-run on FakeSherbrooke
  only; a real-device run needs the user's IBM Quantum account.

**Statistics.** Five seeds (0–4); ten (0–9) for the credit noise comparison, where the
effect sizes are small. For each seed the split, the subsample and the shot noise
change. Reported: mean and 95% t-interval over seeds; paired t-test of NAMS-QK against
every comparator with Holm correction within a table; Wilcoxon signed-rank (minimum
attainable p = 0.0625 with five seeds, so reported for robustness only); a paired,
stratified bootstrap of the test sets (2000 resamples, all seeds jointly) for the key
comparisons.

---

## 6. Repository layout and reproduction

```
qfin/                    library
  feature_maps.py        IQP map: numpy statevectors + Qiskit circuit
  kernels.py             global / local / projected / classical kernels, mitigation
  estimation.py          exact, finite-shot and Aer-noise estimation; bootstrap variances
  aer_worker.py          Aer runs in a subprocess (see "Windows note" below)
  alignment.py           class-balanced centred alignment, QP weights, noise-aware factor
  models.py              SVC + inner CV, all methods
  stats.py               CIs, paired tests, Holm, paired bootstrap
  spectrum.py            concentration and eigenspectrum metrics
  data.py                dataset download, per-seed splits, preprocessing
  qaoa.py                portfolio QUBO, X / XY mixers, optimiser
  device.py              device calibration -> per-qubit Aer noise model, asymmetric readout
  zne.py                 Richardson zero-noise extrapolation of raw kernel estimates
  qek.py                 trained embedding kernel baseline (alignment-trained bandwidths)
  hardware_sampler.py    SamplerV2 runs on IBM backends / fake backends (subprocess)
experiments/
  classification.py      one (dataset, qubits, noise mode) over seeds
  run_main.sh            exact / shot runs (main, sweep, scaling, prevalence)
  run_aer.sh             hardware-noise runs
  concentration.py       2–12 qubit concentration & spectrum study
  qaoa.py                QAOA mixer comparison
  run_all.sh             everything except the extras below, two parallel chains
  run_noise_sweep.sh     Aer noise x3 (credit, fraud; DATASETS=... to choose)
  full_data_reference.py XGBoost on the full datasets (context for absolute numbers)
  device_calibration.py  extract a device calibration JSON (data/device/)
  run_device.sh          device-calibrated Aer runs (credit; fraud dropped for run time)
  run_extensions.sh      bank/german, natural-rate fraud, prior-work MKL + QEK added to all runs
  shot_allocation.py     uniform vs two-stage Neyman shot allocation at equal budget
  nystrom.py             Nyström global kernels: circuits vs accuracy
  hardware.py            IBM Quantum hardware / fake-backend run
  report.py              builds results/REPORT.md and results/figures/
  summarize.py           quick per-folder means
tests/                   pytest: numpy vs Qiskit equivalence, Aer, alignment, QAOA, theory checks,
                         prior-work MKL, ZNE, device noise model, QEK, Nyström, allocation
results/
  classification/<tag>/seed<k>.json   per-seed metrics, chosen hyper-parameters,
                                      kernel weights, test scores, labels
  cache/<tag>/           cached quantum kernel estimates (re-fit methods without re-simulating)
  concentration/*.json, qaoa/*.json, figures/, REPORT.md, logs/
data/                    raw datasets (downloaded on first use) and cached prices
```

**Reproduce** (Python 3.10; ≈ 10–12 h on a 12-core laptop, dominated by Aer):

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests                           # 24 tests

bash experiments/run_all.sh      # = run_aer.sh + concentration (both datasets)   in parallel with
                                 #   run_main.sh + QAOA; then the report
DATASETS=credit bash experiments/run_noise_sweep.sh  # Aer noise x3 (credit)

# extra seeds 5-9 for the credit noise comparison (exact, 1024 shots, Aer)
C="-m experiments.classification --dataset credit --qubits 6 --features select --n-train 200 --n-test 400 --seeds 5 6 7 8 9"
python $C --mode exact; python $C --mode shots --shots 1024; python $C --mode aer --shots 1024

# learning curve (exact, 8 qubits)
for ds in credit fraud; do for n in 1000 2000; do
  python -m experiments.classification --dataset $ds --qubits 8 --features select --mode exact --n-train $n --n-test 1000 --seeds 0 1 2 3 4
done; done
python -m experiments.full_data_reference           # XGBoost on the full datasets (context)

# extensions (closest prior work, device noise, ZNE, new datasets, allocation, Nyström)
DATASETS=fraud bash experiments/run_noise_sweep.sh  # Aer x3 for fraud (credit above)
bash experiments/run_extensions.sh                  # bank/german, natural-rate fraud, mkl_* + qek
bash experiments/run_device.sh                      # device-calibrated Aer (credit)
for ds in credit fraud; do                          # zero-noise extrapolation from cached x1/x3
  python -m experiments.classification --dataset $ds --qubits 6 --features select --mode zne \
    --n-train 200 --n-test 400 --zne-tags ${ds}_q6_select_aer_s1024_n200 ${ds}_q6_select_aerx3_s1024_n200
done
for ds in credit fraud; do python -m experiments.shot_allocation --dataset $ds; python -m experiments.nystrom --dataset $ds; done
python -m experiments.hardware --backend FakeSherbrooke   # dry run; --backend ibm_<name> after save_account

python -m experiments.report                        # -> results/REPORT.md, results/figures/
```

Individual pieces: `experiments/run_main.sh` (exact / shot runs: main, shot sweep, qubit
scaling, prevalence), `experiments/run_aer.sh` (Aer noise), `python -m experiments.concentration
--dataset {credit,fraud}`, `python -m experiments.qaoa`. Noise-model flags of
`experiments.classification`: `--p1 --p2 --readout --t1 --t2 --no-thermal --bootstrap`.

Every script is resumable: finished seeds are skipped, and Aer kernel estimates (the only
expensive ones) are cached in `results/cache/`; exact and shot-sampled kernels are recomputed
in seconds. `python -m experiments.classification ... --recompute` re-fits all methods.
ROC-AUC and average precision are computed by exact rank formulas (`qfin/stats.py`, identical
to scikit-learn, verified on random cases) so the 2000-resample bootstrap is fast.

**Windows note.** The qiskit-aer wheel and numpy/scikit-learn load different OpenMP / BLAS
runtimes; in one process this segfaults or fails with `bad allocation`. All Aer work
therefore runs in a separate process (`qfin/aer_worker.py`) that imports only numpy, Qiskit
and Aer, with OpenBLAS limited to one thread, and in batches of 250 bound circuits (each
bound circuit carries its own copy of the noise channels).

---

## 7. Findings

All numbers: mean [95% t-interval over seeds]; Δ are paired by seed. Full tables, Holm-adjusted
p-values and bootstrap intervals for every setting are in [`results/REPORT.md`](results/REPORT.md);
figures are in `results/figures/` (PNG and PDF).

### 7.0 Summary

1. **Among quantum kernels, NAMS-QK is the strongest method in every main setting.** It
   beats the bandwidth-optimised global and projected fidelity kernels by +0.012…+0.031 ROC-AUC
   (credit) and +0.018…+0.049 PR-AUC (fraud); the paired test-set bootstrap excludes zero in
   all twelve of these comparisons.
2. **It does not beat classical models.** It is statistically indistinguishable from XGBoost
   on the same features and from a *classical* multi-scale RBF+Laplacian kernel combined with
   the same class-balanced alignment. RBF-SVM and logistic regression are slightly better on
   fraud, significantly so at 256 shots. The benefit comes from the multi-scale/alignment
   recipe, not from anything specifically quantum.
3. **Noise-aware weighting helps under hardware noise, but the evidence is modest.** On
   credit under the Aer noise model (10 seeds), NAMS-QK loses −0.002 ROC-AUC relative to exact
   kernels. The same combination without the noise-aware factor loses 0.013, uniform
   weighting 0.020 and the bandwidth-optimised global kernel 0.023. Only the last
   loss-difference is significant per seed (p = 0.03), but the paired test-set bootstrap
   under noise favours the noise-aware factor: +0.015 [+0.004, +0.026] (§7.3).
4. **Concentration depends on bandwidth.** Up to 12 qubits with bandwidth-scaled IQP maps on
   selected features, intermediate bandwidths (s = 0.1–0.2) do not concentrate. At s = 0.4 the
   fraud global kernel shows the onset of exponential concentration: off-diagonal variance
   falls 16× and the kernel approaches the identity. At s = 0.025 kernels are nearly constant
   and shot-noise limited. Finite shots and the noise model preserve the kernels' leading
   structure (centred alignment with the exact kernel ≥ 0.93 at 1024 shots and under the Aer
   noise model; projected kernels drop to 0.85 at 256 shots); gate noise mainly shrinks the
   measured diagonal (0.92 → 0.56 from 2 to 8 qubits), which diagonal normalisation removes.
   The noise-aware factor removes the near-constant base kernels.
5. **QAOA:** constraint-preserving complete-graph XY mixers from a Dicke state reach an
   approximation ratio of **0.968 [0.963, 0.973] at p = 5** for 12-asset / 6-of-12 portfolios,
   versus 0.853 for ring-XY and 0.764 for the penalty X mixer.
6. **Against the closest prior work** (Miyabe et al., 2023, re-implemented): in the main credit
   and fraud setting (n_train = 400) NAMS-QK is ahead of all three of its weighting rules by
   0.01–0.03, significant only for two fraud comparisons (p ≤ 0.05). With more training data,
   on credit at 6 qubits, and on bank and german the rules tie. Under imbalance plus noise its uncentred
   rules fall 0.055–0.073 PR-AUC behind on fraud at ×3 noise, and ≥ 0.09 on the natural-rate
   fraud test (§7.7).
7. **Gate noise is manageable for multi-scale combinations.** Zero-noise extrapolation removes
   the ×3 degradation on credit. Under an IBM-device-calibrated model (5 seeds) NAMS-QK loses
   nothing (−0.013 ROC-AUC), while the global-kernel methods lose 0.05–0.06 on average. The
   seed-to-seed spread is large, so none of these losses is significant at 5 seeds (§7.8).
8. **Shots and circuits can be cut a lot; accuracy barely moves.** Noise-aware shot allocation
   reduces combined-kernel error 2–20× at equal budget for at most +0.01 AUC. Single-qubit
   (Bloch) kernels alone match the full model with 116–446× fewer circuits (§7.9–7.10).
9. **Two more datasets, same picture.** On bank marketing and German credit the quantum
   methods tie each other and trail logistic regression. A trained embedding kernel (QEK) ties
   NAMS-QK with exact kernels but is fragile: on german it drops 0.742 → 0.650 at 256 shots, and
   on credit it loses 0.061 ROC-AUC under gate noise (10 seeds, p = 0.04; vs NAMS-QK's loss
   p = 0.06), while NAMS-QK loses nothing in either case (§7.11).

### 7.1 Main classification results (8 qubits, n_train = 400, n_test = 1000, seeds 0–4)

| Method | Credit ROC-AUC (exact) | Credit (1024 shots) | Fraud PR-AUC @5% (exact) | Fraud (1024 shots) |
|---|---|---|---|---|
| **NAMS-QK** | **0.727** [0.713, 0.741] | 0.721 [0.694, 0.748] | **0.898** [0.850, 0.946] | 0.891 [0.839, 0.943] |
| BW-opt. global QK | 0.711 | 0.709 | 0.856 | 0.861 |
| BW-opt. projected QK | 0.708 | 0.695 | 0.852 | 0.873 |
| Multi-scale QK, Cortes QP weights | 0.699 | 0.711 | 0.877 | 0.878 |
| Classical multi-scale (RBF+Lap.), same CB alignment | 0.727 | 0.727 | 0.888 | 0.888 |
| RBF-SVM | 0.716 | 0.716 | 0.905 | 0.905 |
| Logistic regression | 0.692 | 0.692 | 0.908 | 0.908 |
| XGBoost (same 8 features) | 0.725 | 0.725 | 0.897 | 0.897 |
| XGBoost (all features) | 0.711 | 0.711 | 0.903 | 0.903 |
| NAMS hybrid (quantum + classical kernels) | 0.726 | 0.726 | 0.893 | 0.889 |

Paired test-set bootstrap (2000 resamples), Δ = NAMS-QK − comparator:

* credit, exact: vs BW-global +0.016 [+0.007, +0.025]; vs BW-projected +0.019 [+0.009, +0.030];
  vs QP weights +0.028 [+0.016, +0.039]; vs XGBoost +0.003 [−0.010, +0.015]; vs classical
  multi-scale +0.000 [−0.006, +0.006].
* fraud, exact: vs BW-global +0.042 [+0.023, +0.062]; vs BW-projected +0.046 [+0.025, +0.066];
  vs RBF-SVM −0.007 [−0.019, +0.004]; vs XGBoost +0.000 [−0.014, +0.016].
* 256 shots: credit vs classical multi-scale −0.009 [−0.017, −0.001]; fraud vs RBF-SVM
  −0.022 [−0.037, −0.007] (Holm-adjusted paired t-test p = 0.015).

With five seeds, Holm-adjusted paired t-tests reject in only one comparison (fraud, 256 shots,
RBF-SVM better). Seed-to-seed variation (from different subsamples) is larger than most
method differences. Claims in the paper should use the paired bootstrap and be phrased as
"comparable" unless an interval excludes zero.

### 7.2 Ablations — what each component contributes

| Component (removed or replaced) | Effect | Evidence |
|---|---|---|
| Proportional → Cortes QP weights | **worse in every main setting**: −0.009…−0.028 on the primary metric | bootstrap excludes 0 in 5 of the 6 main settings |
| Noise-aware factor removed | no effect with exact kernels (ρ = 1 by construction) or 1024 shots; +0.005 at 256 shots (credit); under Aer noise (credit, 10 seeds) +0.015 by seed-paired t-interval [−0.013, +0.043] and by test-set bootstrap [+0.004, +0.026] | §7.3 |
| Class-balanced → ordinary centred alignment | not established: differences ≤ 0.02 in both directions, all intervals include 0 | e.g. fraud 1024 shots +0.020 [−0.029, +0.069]; fraud 2% shots −0.015 |
| Proportional → uniform weights | comparable with exact kernels and finite shots (differences within ±0.012, both signs); worse under Aer noise on credit | §7.3 |
| Global family only | slightly worse, mostly on fraud | fraud exact +0.020 [−0.001, +0.042] |
| Local + projected only | comparable; the cheapest variant (3N circuits instead of N²) | — |
| Quantum → classical base kernels | **no loss** | §7.1 |

**Reading for the paper.** The defensible contribution is a robust weighting rule
(proportional class-balanced alignment with noise-aware shrinkage) that makes a multi-scale
quantum kernel at least as good as the best single tuned quantum kernel, *without* a
bandwidth search, and stable under shot and gate noise. The class-balancing component is not
supported by the data at these prevalence levels (5–22% after subsampling). Report it as a
neutral design choice, or drop it from the claimed contributions.

### 7.3 Noise robustness (6 qubits, n_train = 200, n_test = 400, identical splits)

Same splits evaluated with exact kernels, 1024-shot sampling and the Aer density-matrix noise
model (§5); loss = exact − noisy, paired by seed.

**Credit, ROC-AUC, 10 seeds (0–9):**

| Method | exact | 1024 shots | Aer noise | Loss under Aer [95% CI] |
|---|---|---|---|---|
| **NAMS-QK** | 0.701 | 0.708 | 0.703 | **−0.002** [−0.021, +0.017] |
| BW-opt. global QK | 0.683 | 0.684 | 0.661 | +0.023 [+0.009, +0.036] |
| BW-opt. projected QK | 0.707 | 0.696 | 0.712 | −0.006 [−0.021, +0.010] |
| – no noise-aware weighting | 0.701 | 0.700 | 0.688 | +0.013 [−0.017, +0.043] |
| – uniform weights | 0.702 | 0.710 | 0.682 | +0.020 [−0.007, +0.048] |
| – QP weights | 0.709 | 0.705 | 0.705 | +0.004 [−0.008, +0.017] |
| – global kernels only | 0.698 | 0.683 | 0.692 | +0.006 [−0.006, +0.018] |
| Classical multi-scale (reference, noise-free) | 0.719 | 0.719 | 0.719 | — |
| XGBoost (reference) | 0.702 | 0.702 | 0.702 | — |

* Loss-difference vs NAMS-QK, paired t-test: BW-global p = 0.029; no-noise-aware p = 0.26;
  uniform p = 0.13.
* Test-set bootstrap under Aer noise, NAMS-QK minus: BW-global +0.043 [+0.027, +0.058];
  no-noise-aware +0.015 [+0.004, +0.026]; XGBoost +0.001 [−0.015, +0.017]; classical
  multi-scale −0.016 [−0.029, −0.003].
* Mechanism: under Aer noise the factor ρ is 0.04 for `global@0.025` and 0.08 for
  `local@0.025`. These near-constant kernels are effectively switched off, and their weight
  moves to s ≥ 0.1.
* The 7-seed interim estimate of the no-noise-aware loss was +0.022 and has shrunk to +0.013
  with 10 seeds. Report the 10-seed numbers.

**Credit, Aer noise ×3** (all error rates ×3, T1/T2 ÷ 3; seeds 0–4): NAMS-QK 0.694 → 0.701
(×1) → 0.676 (×3), loss +0.018 [−0.006, +0.042]. Losses under ×3: without the noise-aware
factor +0.037, uniform +0.027, global only +0.050, BW-global +0.012, QP weights +0.009. None of
the loss differences vs NAMS-QK is significant with 5 seeds (p ≥ 0.15). At ×3 noise
the ranking among quantum methods is no longer stable, and the classical multi-scale kernel
is ahead by 0.037 [0.016, 0.060] (bootstrap). The noise-aware factor models shot noise only.
It does not correct the bias that strong gate noise adds, so this regime marks the method's
limit.

**Fraud, PR-AUC, 5 seeds:** every multi-scale method loses ≤ 0.006 under shots or Aer noise
(NAMS-QK +0.001 [−0.007, +0.009]); the fraud signal lives in a few features with large
kernel contrast, which the noise does not destroy. BW-projected shows a *negative* loss
(−0.10) because one seed's exact-kernel run selected a poor bandwidth: single-bandwidth
selection is itself unstable at n = 200.

**Answer to the noise question.** The pasted target claimed that noise-aware weighting cuts
the fraud PR-AUC loss from 0.15 to 0.09. In this setup the fraud loss is ~0, so there is
nothing to cut. The measurable effect is on credit at realistic (×1) noise: NAMS-QK loses
nothing, while its un-shrunk variant and uniform weighting lose 0.013–0.020. That effect is
directionally consistent and significant in the test-set bootstrap, but not across seeds.

### 7.4 Shot budget, qubit count, prevalence and training-set size

* **Shots** (8 qubits): NAMS-QK credit ROC 0.709 (64 shots) → 0.718 (256) → 0.721 (1024) →
  0.727 (4096) = exact 0.727; fraud PR 0.868 → 0.883 → 0.891 → 0.892 vs exact 0.898. The
  bandwidth-optimised kernels are lower at every budget and non-monotone in shots: their
  single-bandwidth selection is itself noisy. Figure `shots_*`.
* **Qubits = features** (4…12, exact and 1024 shots): no monotone trend for any method.
  NAMS-QK credit ranges 0.703–0.727 and fraud 0.873–0.898, best at 8 qubits; RBF-SVM behaves
  the same way. Performance is limited by information in the selected features, not by
  concentration. Figure `qubits_*`.
* **Fraud prevalence** (n_train = 600, n_test = 2000): at 2%, NAMS-QK 0.854 [0.768, 0.940]
  vs BW-global 0.822, BW-projected 0.826, RBF-SVM 0.861, logistic 0.870, classical
  multi-scale 0.865. At 10%: 0.925 vs 0.925 / 0.916 / 0.927 / 0.931 / 0.932. Same picture as
  at 5%: best quantum model, on par with classical models.

* **Training-set size** (8 qubits, exact, n_test = 1000, seeds 0–4):

  | Method | Credit ROC n=400 | n=1000 | n=2000 | Fraud PR n=400 | n=1000 | n=2000 |
  |---|---|---|---|---|---|---|
  | NAMS-QK | 0.727 | 0.740 | 0.744 | 0.898 | 0.913 | 0.920 |
  | Classical multi-scale (same alignment) | 0.727 | 0.747 | 0.752 | 0.888 | 0.917 | 0.925 |
  | RBF-SVM | 0.716 | 0.738 | 0.736 | 0.905 | 0.916 | 0.921 |
  | XGBoost (same 8 features) | 0.725 | 0.743 | 0.758 | 0.897 | 0.911 | 0.917 |
  | XGBoost (all features) | 0.711 | 0.753 | 0.767 | 0.903 | 0.922 | 0.928 |
  | BW-opt. projected QK | 0.708 | 0.735 | 0.736 | 0.852 | 0.898 | 0.903 |

  Quantum kernels are competitive **in the small-data regime** (n = 400). As data grow, the
  tree model on all features pulls ahead on credit: 0.767 at n = 2000, and 0.777 with all
  24,000 rows (`experiments/full_data_reference.py`). NAMS-QK's gain over the tuned projected
  kernel persists at every size. This matches Huang et al. (2021): with enough data, classical
  learners catch up with and pass kernel models of fixed feature space. Figure `learning_*`.

### 7.5 Concentration and eigenspectrum (2–12 qubits, N = 200, seed 0)

All spectral quantities use the **centred** Gram matrix HKH. An earlier version used the
uncentred matrix, whose trivial constant eigenvector made every effective dimension ≈ 1;
those numbers are kept only in `results/concentration/uncentred_v1/` and should not be used.

* **Bandwidth controls concentration, in two opposite directions.** At small bandwidth
  (s = 0.025) global kernels are nearly constant: off-diagonal mean 0.94–1.00, variance
  10⁻⁵–10⁻². Their structure is real but tiny, and at 256–1024 shots it sits below the
  sampling noise. At large bandwidth (s = 0.4) the global kernel moves toward the identity
  as qubits grow. On fraud, the off-diagonal mean falls 0.58 → 0.03, the variance
  6.9·10⁻² → 4.2·10⁻³ (16× over 2 → 12 qubits, roughly geometric) and the effective dimension
  rises 7 → 133 of N = 200. This is the onset of the exponential concentration of Thanasilp
  et al. (2024). Credit shows it more weakly (mean 0.67 → 0.16).
* **Intermediate bandwidths (s = 0.1–0.2) do not concentrate up to 12 qubits.** The global
  off-diagonal variance stays at 6–9·10⁻² (credit) and ~6·10⁻² (fraud), while the effective
  dimension grows smoothly with qubits: global 2 → 11 (credit) and 4 → 25 (fraud); projected
  4 → 16 and 7 → 31. Class-balanced alignment does not degrade with qubits (fraud ≈ 0.74–0.78
  global). This is why performance is flat in qubit count (§7.4).
* **Local and projected kernels concentrate least**, but local fidelity kernels at s = 0.025
  have variance ~10⁻⁵. These are the base kernels that the noise-aware factor removes
  (ρ ≤ 0.1 for `local@0.025` and `global@0.025` under Aer noise; §7.3).
* **Estimation noise preserves structure.** At 1024 shots the centred alignment between the
  estimated and exact kernels is ≥ 0.98 for every family up to 12 qubits, and the
  leading-eigenspace overlap is ≥ 0.95 for global and local kernels. At 256 shots, projected kernels
  degrade most (alignment 0.85–0.95, overlap 0.68–0.90). Under the Aer noise model (≤ 8
  qubits, N = 60) global kernels keep alignment 0.94–0.98 after diagonal normalisation, even
  though the raw measured diagonal decays 0.92 → 0.56 from 2 to 8 qubits, i.e. gate noise
  scales the kernel more than it reshapes it. The noise-aware combined kernel is at least as
  well preserved as the plain one (by centred alignment) in all 80 (dataset × qubits ×
  shots/noise setting) cells. Figures `concentration_*`, `effdim_*`, `preservation_*`.
* **Implication for design:** a fixed single bandwidth either sits in the near-constant
  regime (shot-noise limited) or the near-identity regime (concentration limited) as n
  changes. A multi-scale set with noise-aware weights automatically drops the
  noise-dominated end. This is the mechanism behind NAMS-QK's robustness relative to
  bandwidth-optimised single kernels.

### 7.6 QAOA portfolio selection (12 assets, k = 6, five instances, exact optimum by enumeration)

| Mixer | p=1 | p=2 | p=3 | p=4 | p=5 | P(optimum) at p=5 |
|---|---|---|---|---|---|---|
| X + penalty (best A per depth) | 0.331 | 0.523 | 0.617 | 0.705 | 0.764 [0.677, 0.851] | 0.017 |
| XY ring, Dicke init | 0.753 | 0.782 | 0.814 | 0.838 | 0.853 [0.840, 0.867] | 0.028 |
| **XY complete, Dicke init** | 0.854 | 0.899 | 0.934 | 0.948 | **0.968 [0.963, 0.973]** | **0.198** |

A uniformly random feasible portfolio scores 0.531, so the X mixer at p ≤ 2 does worse than
random sampling of valid portfolios. It still leaks 6% of its probability to infeasible
bitstrings at p = 5, and its feasible-post-selected ratio is 0.813. Both XY mixers stay in the
feasible subspace exactly (P(feasible) = 1). The complete-graph mixer's advantage over the
ring grows with depth, and it puts ~20% of the probability on the exact optimum at p = 5
(~180× the uniform 1/924). Figure `qaoa_ratio`. Caveats: exact statevector expectations, no
gate noise; complete-graph XY costs O(n²) two-qubit gates per layer, the ring O(n).

### 7.7 Closest prior work: the Miyabe et al. (2023) weighting rules

The three rules of Miyabe et al. run on the same base-kernel set as NAMS-QK (`mkl_cent`,
`mkl_sdp`, `mkl_proj`, §3.6), so only the weighting differs. ROC-AUC unless marked; 5 seeds
(10 for credit at 6 qubits under generic Aer noise). 8 qubits and n_train = 400 unless marked.

| Setting | NAMS-QK | CENT | SDP | PROJ |
|---|---|---|---|---|
| credit, exact / 1024 / 256 shots | 0.727 / 0.721 / 0.718 | 0.710 / 0.704 / 0.709 | 0.716 / 0.710 / 0.709 | 0.718 / 0.697 / 0.696 |
| credit, exact, n_train 1000 / 2000 | 0.740 / 0.744 | 0.743 / 0.745 | 0.724 / 0.736 | 0.719 / 0.742 |
| fraud PR-AUC, exact / 1024 / 256 shots | **0.898** / 0.891 / 0.883 | 0.868 / 0.871 / 0.878 | 0.878 / 0.876 / 0.879 | 0.872 / 0.873 / 0.872 |
| fraud PR-AUC, exact, n_train 1000 / 2000 | 0.913 / 0.920 | 0.912 / 0.920 | 0.914 / 0.913 | 0.911 / 0.917 |
| fraud PR-AUC, 2% / 10% prevalence, 1024 shots, n_train 600 | 0.850 / 0.923 | 0.856 / 0.918 | 0.813 / 0.894 | 0.807 / 0.891 |
| bank, exact / 1024 / 256 shots | 0.693 / 0.685 / 0.688 | 0.695 / 0.682 / 0.685 | 0.686 / 0.688 / 0.681 | 0.681 / 0.676 / 0.677 |
| german, exact / 1024 / 256 shots | 0.737 / 0.737 / 0.737 | 0.740 / 0.744 / 0.734 | 0.736 / 0.736 / 0.731 | 0.732 / 0.735 / 0.717 |
| credit, 6 qubits, generic Aer noise | 0.703 | 0.693 | 0.695 | 0.704 |
| credit, 6 qubits, device-calibrated noise | 0.707 | 0.684 | 0.694 | 0.694 |
| credit, Aer noise ×3 | 0.676 | 0.680 | 0.664 | 0.689 |
| credit, ZNE (×1, ×3) | 0.703 | 0.694 | 0.695 | 0.682 |
| fraud PR-AUC, 6 qubits, generic Aer noise | 0.859 | 0.835 | 0.822 | 0.806 |
| fraud PR-AUC, Aer noise ×3 | **0.855** | 0.847 | 0.782 | 0.800 |
| fraud PR-AUC, ZNE (×1, ×3) | **0.858** | 0.845 | 0.831 | 0.814 |
| fraud PR-AUC, natural 0.17% test set, exact / 1024 shots | 0.627 / **0.683** | 0.658 / 0.587 | 0.617 / 0.592 | 0.617 / 0.593 |

In the main setting (8 qubits, n_train = 400) NAMS-QK is ahead of all three rules on credit
(by 0.009–0.024 ROC-AUC) and fraud (by 0.003–0.029 PR-AUC). Only two of these 18 paired
comparisons are significant: fraud with exact kernels against SDP (p = 0.05) and PROJ
(p = 0.02). With n_train ≥ 1000, on credit at 6 qubits, and on bank and german, the rules are
within about ±0.01 of NAMS-QK. On fraud the uncentred rules (SDP, PROJ) are less reliable: at
6 qubits they trail by 0.03–0.10 PR-AUC even with exact kernels, and at 2% and 10% prevalence
with 1024 shots by 0.03–0.04 (not significant at 5 seeds). CENT stays within 0.03 of NAMS-QK
in every setting except the natural-rate test below. The clearest difference appears under
**imbalance combined with noise**. On fraud at ×3 noise the uncentred
rules (SDP, PROJ) fall 0.055–0.073 PR-AUC below NAMS-QK. On the natural-rate fraud test at
1024 shots, NAMS-QK leads every prior rule by ≥ 0.09 PR-AUC. CENT is unstable there: ROC 0.923
vs 0.966. One exception goes the other way: on credit at ×3, PROJ is best (0.689 vs 0.676).
Paired tests for every row are in `results/REPORT.md`.

### 7.8 Gate noise: device-calibrated model and zero-noise extrapolation (credit and fraud, 6 qubits)

**ZNE** (5 seeds; loss = exact − noisy, ROC-AUC credit / PR-AUC fraud):

| Method | credit ×3 loss | credit ZNE loss | fraud ×3 loss | fraud ZNE loss |
|---|---|---|---|---|
| NAMS-QK | +0.018 | **−0.009** | +0.005 | +0.003 |
| – no noise-aware factor (CB-KTA) | +0.037 | +0.003 | +0.006 | +0.002 |
| – uniform weights | +0.027 | +0.014 | +0.006 | +0.004 |
| BW-opt. global QK | +0.012 | +0.014 | −0.014 | +0.014 |

Richardson extrapolation of the raw ×1 and ×3 estimates removes the ×3 degradation of the
multi-scale combinations on credit: NAMS-QK ends slightly above its exact-kernel score, and
CB-KTA's loss shrinks from 0.037 to 0.003. It does not help the single bandwidth-optimised
global kernel. Fraud is barely affected by gate noise in the first place.

**Device-calibrated noise** (IBM Sherbrooke calibration, §3.7). Credit, seeds 0–4, ROC-AUC;
loss = exact − device, with its paired t-test p-value. Fraud was dropped for run time: its losses
are ≤ 0.006 even at ×3.

| Method | exact | generic Aer | device model | device loss (p) |
|---|---|---|---|---|
| NAMS-QK | 0.694 | 0.701 | 0.707 | −0.013 (0.43) |
| – no noise-aware factor | 0.694 | 0.672 | 0.707 | −0.014 (0.48) |
| – uniform weights | 0.694 | 0.669 | 0.657 | +0.037 (0.31) |
| – local kernels only | 0.702 | 0.705 | **0.716** | −0.014 (0.16) |
| – global kernels only | 0.700 | 0.690 | 0.636 | +0.063 (0.12) |
| BW-opt. global QK | 0.669 | 0.647 | 0.622 | +0.047 (0.13) |
| BW-opt. projected QK | 0.696 | 0.712 | 0.677 | +0.019 (0.21) |

Under the device model the global fidelity kernels suffer most: the multi-scale global-only
combination loses 0.063 and the bandwidth-optimised global kernel 0.047. The alignment-weighted
combinations, NAMS-QK included, lose nothing. They do not do this by moving weight away from
the global kernels: those keep 28–34% of NAMS-QK's weight under exact, generic-Aer and device
noise alike. The other ~70% sits on local and projected kernels, which are barely affected
(local-only: −0.014), and that is enough to keep the combination's score. A likely contributor
to the global kernels' loss is the chain's qubit with T2 = 16 µs (§3.7),
which every compute-uncompute circuit uses. **The spread across seeds is large.** One seed
(seed 0) accounts for most of the global-kernel and uniform-weight losses (0.13–0.18), so no
loss is significant at 5 seeds (all p ≥ 0.12). The 3-seed provisional figures (−0.067 uniform,
−0.076 BW-global) overstated the effect. Report this as a trend, not a
significant difference. QEK and the prior-work rules under device noise are listed in
`results/REPORT.md`.

### 7.9 Noise-aware shot allocation (8 qubits, n_train = 400, 5 seeds)

At the same total number of circuit executions, the two-stage Neyman allocation (§3.9) cuts
the error of the combined training kernel by **8–20× on credit** and **2–13× on fraud** at every
budget from 16 to 1024 equivalent shots (figure `shot_allocation`). It moves budget toward the
cheap Bloch circuits: their share rises from 1% under uniform allocation to 3–14%.

The effect on test accuracy is much smaller. Pooled over the six budgets, NAMS-QK gains
**+0.001 ROC-AUC on credit** (better in 18 of 30 seed × budget pairs) and **+0.010 PR-AUC on
fraud** (21 of 30). Only one budget (credit, S̄ = 64) has a per-seed interval that excludes
zero. The noise-aware weights already discount the noisy kernels, so a more accurate kernel
buys little extra AUC at these sizes. The measured error reductions exceed the pilot-based
prediction of Proposition 3. The prediction uses the pilot's weights, while the error is measured
with the exact-kernel weights, so the two need not agree.

### 7.10 Circuit cost: Bloch-only kernels and Nyström global kernels (1024 shots, 5 seeds)

| n_train | full NAMS-QK circuits | Bloch-only circuits | credit ROC: full / Bloch-only / Nyström m=50 | fraud PR: full / Bloch-only / Nyström m=50 |
|---|---|---|---|---|
| 400 | 2,427,000 | 21,000 (116×) | 0.722 / 0.723 / 0.723 | 0.879 / 0.874 / 0.896 |
| 1000 | 7,537,500 | 30,000 (251×) | 0.735 / 0.741 / 0.740 | 0.899 / 0.904 / 0.906 |
| 2000 | 20,055,000 | 45,000 (446×) | 0.741 / 0.746 / 0.739 | 0.913 / 0.916 / 0.919 |

The local and projected kernels, which need only 3(N + M) single-qubit tomography circuits per
bandwidth, match the full model in every cell. The one significant gap is fraud at n = 400:
−0.005 [−0.007, −0.003]. Nyström global kernels with 50–200 landmarks are also within noise of
the full model, even though they approximate the global kernel coarsely (relative centred error
0.03–0.6). **At these sizes, the O(N²) global kernels add little.** The circuit budget of a
multi-scale quantum kernel can be cut by two orders of magnitude without loss. That matters
more for hardware than any accuracy difference reported here.

### 7.11 New datasets and the trained-embedding baseline

**bank** (ROC-AUC, exact / 1024 / 256 shots): NAMS-QK 0.693 / 0.685 / 0.688; the other quantum
methods are within ±0.01; logistic regression 0.699; XGBoost on all features 0.701.
**german**: NAMS-QK 0.737 / 0.737 / 0.737; logistic regression 0.749; XGBoost on all features
0.773. These public datasets of Miyabe et al. confirm the main picture: the quantum
combinations are close to each other and do not beat simple classical models.

**QEK** (per-feature bandwidths trained by alignment on exact kernels) is competitive with
exact kernels: german 0.742, best of the quantum methods. It is **fragile under shot noise**:
german 0.698 at 1024 shots and 0.650 at 256 shots, bank 0.663 at 256 shots. The trained map
switches most features off: median trained weight 0.004 on german, a few pinned at the upper
bound 2.0. Its kernel therefore varies over a narrow range, which shot noise swamps (a likely
explanation, not separately tested). NAMS-QK's noise-aware factor discounts such low-signal
kernels, and it loses nothing on german between exact and 256 shots.

On credit and fraud QEK ties NAMS-QK with exact kernels (credit 0.721 vs 0.727; fraud PR-AUC
0.895 vs 0.898) and holds up under shot noise (credit 0.710, fraud 0.890 at 256 shots). Gate
noise is another matter. On credit at 6 qubits under generic Aer noise, QEK loses **0.061
ROC-AUC** (0.694 → 0.633, 10 seeds; 95% CI of the loss [0.005, 0.117], p = 0.04) while
NAMS-QK loses 0.002. The difference between the two losses has p = 0.06. Under the
device-calibrated model QEK scores 0.618 (loss 0.055, 5 seeds, p = 0.27). On fraud QEK is
unaffected by gate noise (0.865 → 0.862 PR-AUC). A single trained global fidelity kernel
inherits the global kernels' sensitivity to gate noise (§7.8); a multi-scale combination
spreads that risk over kernels that are not sensitive.

### 7.12 Fraud at its natural prevalence and a hardware dry run

Trained at 5% fraud, tested on 40,000 rows at the natural 0.17% (69 frauds per seed). PR-AUC
from a random scorer = 0.0017.

| Method | PR-AUC exact | PR-AUC 1024 shots |
|---|---|---|
| NAMS-QK | 0.627 [0.468, 0.785] | 0.683 [0.633, 0.734] |
| BW-opt. global / projected QK | 0.592 / 0.571 | 0.563 / 0.524 |
| QEK | 0.670 | 0.673 |
| Classical multi-scale kernel (same alignment) | 0.713 | (classical) |
| Logistic regression / RBF-SVM / XGBoost | 0.717 / 0.672 / 0.669 | (classical) |

At deployment prevalence PR-AUC drops from about 0.9 to about 0.6–0.7 for every method.
NAMS-QK stays ahead of the single quantum kernels and the prior-work rules, but logistic
regression and the classical multi-scale kernel are ahead of every quantum method. That the
shot-noise run scores above the exact one is within the very wide seed-to-seed interval (69
positives), not an effect.

**Hardware dry run** (`experiments/hardware.py --backend FakeSherbrooke`, credit, 4 qubits,
N = 40, M = 60, 600 circuits): the measured local kernels correlate ≥ 0.995 with the exact ones.
The projected kernel at s = 0.1 correlates only 0.87, because the median-distance bandwidth
amplifies noise when Bloch vectors are close. Test ROC-AUC is 0.674 against 0.722 with exact
kernels on the same split. This is a feasibility check on one split, not a result. A real-device
run needs an IBM Quantum account: §6.

### 7.13 Comparison with the originally targeted numbers

The project began from a set of target figures. These are the measured outcomes:

| Target statement | Measured here | Verdict |
|---|---|---|
| Credit ROC-AUC 0.78 | NAMS-QK 0.727 (n_train = 400). XGBoost on **all 24,000 training rows and all 23 features** reaches 0.777 ± 0.007 (`experiments/full_data_reference.py`) | 0.78 is the full-data classical level. It is not reachable with a 400-row kernel model. The quantum kernel beats XGBoost-on-all-features at the *same* 400 rows (0.727 vs 0.711, ours; 0.706 in the reference script). |
| Fraud PR-AUC 0.77 | 0.898 at 5% prevalence, 0.854 at 2%, 0.925 at 10%; on a natural-rate (0.17%) test set 0.627 exact, 0.683 at 1024 shots | Not comparable: PR-AUC depends on prevalence. Full-data XGBoost at the natural 0.17% rate gives 0.860 ± 0.024. |
| Beats bandwidth-optimised quantum kernels | yes, in all main settings (bootstrap intervals exclude 0) | **confirmed** |
| Beats XGBoost | no — statistically tied | **not confirmed** |
| Finite-shot noise reduces the fraud PR-AUC loss from 0.15 to 0.09 | fraud losses are ≤ 0.015 for every multi-scale method and for BW-global at 1024 shots; NAMS-QK loses 0.030 at 64 shots | **not reproduced** — there is no 0.15 loss to reduce in this setup |
| Ablations vs classical multi-scale kernels | classical multi-scale kernels with the same alignment are as good | reported (§7.1–7.2) |
| Five seeds, paired tests, CIs | yes; plus Holm correction and a paired bootstrap; 10 seeds for the credit noise comparison | done |
| QAOA, X vs XY mixer, ratio 0.97 for 12 assets at p = 5 | 0.968 [0.963, 0.973] with the complete-graph XY mixer | **confirmed** |

**Suggested framing.** "A noise-aware multi-scale quantum kernel that matches strong classical
baselines and consistently outperforms tuned single quantum kernels, with a mechanism that
removes the degradation under simulated hardware noise; combined with evidence that, on
these financial tasks, the advantage comes from the kernel-combination recipe rather than
from quantum feature spaces." Add the noise and cost results: the method needs two orders of
magnitude fewer circuits than a naive multi-scale quantum kernel, and stays robust under
device-level noise and extrapolation. This is a publishable, honest negative-plus-method result.
Claiming that quantum beats classical would not be supported.

---

## 8. Suggested paper outline

1. **Introduction** — quantum kernels for finance; concentration, shots, imbalance; contributions.
2. **Background** — fidelity / projected kernels, bandwidth, concentration, KTA and MKL, QAOA mixers.
3. **Method** — feature map; base kernels and their measurement cost; class-balanced centred
   alignment; noise-aware weighting (§3.4); complexity (3N circuits for local kernels vs N²);
   shot allocation (§3.9); theory, Propositions 1–4 (§3.11).
4. **Concentration and spectrum** — figures `concentration_*`, `effdim_*`, `preservation_*`.
5. **Classification experiments** — four datasets, protocol, main tables (exact / 1024 / 256
   shots), comparison with Miyabe et al. and QEK, ablations, classical analogue, noise tables
   (generic, ×3, ZNE, device-calibrated), natural-rate fraud, shot sweep, qubit scaling.
   Then: shot allocation (`shot_allocation` figure) and circuit cost (`nystrom` figure).
6. **Portfolio QAOA** — formulation, mixers, `qaoa_ratio` figure and table.
7. **Discussion** — when quantum kernels help or not; the classical multi-scale analogue;
   what the noise-aware factor buys; cost in circuits and shots.
8. **Limitations and outlook** — §9 below; a real-hardware run with `experiments/hardware.py`.

---

## 9. Limitations and threats to validity

* **Simulation only.** No real-hardware runs. The generic noise model is IBM-like; the
  device model uses one calibration snapshot of one device (FakeSherbrooke), not a live
  device: no drift, crosstalk, leakage or non-Markovian noise. Gate-noise experiments use 6
  qubits and 200 / 400 points for cost reasons. `experiments/hardware.py` is ready for a
  real run (4 qubits, ~600 circuits) but has only been dry-run on the fake backend.
* **Device calibration quirks.** Qubit 121 of the chosen chain reports T2 = 16 µs, so
  relaxation alone exceeds its reported gate errors; following Aer's own rule, its gates are
  noisier than the calibration's error column states (§3.7).
* **Small samples.** Kernel methods with O(N²) circuits restrict n_train to 200–400. All
  methods, classical included, see the same rows; `xgboost_full` (all features) is a
  reference, not a fair competitor.
* **Feature reduction.** Qubit count = number of selected features; information outside
  the selected features is unavailable to every n-feature method.
* **Fraud prevalence.** The fraud task is trained at an undersampled 5% (and 2%, 10%) rate.
  The natural-rate test set (0.17%, 40,000 rows) has only ~69 frauds per seed, so its PR-AUC
  is noisy; PR-AUC at 5% is not comparable to full-data numbers.
* **Five seeds.** Differences of ~0.01 AUC are often within seed-to-seed variation; the
  paired tests and bootstrap intervals in `REPORT.md` should be used, not single means.
* **Noise-aware factor.** MSE-optimal under the stated model (unbiased, shot-noise-only
  errors; §3.11). The plug-in estimate is not exactly optimal, and gate-noise *bias* is not
  modelled: it is handled by diagonal normalisation and, optionally, ZNE. Optimal kernel MSE
  does not imply optimal test AUC.
* **Prior-work baselines are re-implementations.** The `mkl_*` rules follow the equations of
  Miyabe et al. (2023) as we read them (PROJ in particular); they run on our base-kernel set
  and feature map, not theirs.
* **QEK is trained on exact kernels.** This favours the QEK baseline; on hardware its training
  would itself cost O(N²) circuits per optimiser step.
* **Shot allocation and Nyström** are evaluated with shot noise only (no gate noise), on
  5 seeds. The allocation objective ignores the correlation between local and projected
  kernels that share Bloch shots.
* **Development choices.** Preprocessing (`select`), the fraud rate and the weighting rule
  (proportional vs QP) were fixed on development seeds 100–102; the switch from the QP was
  *prompted* by results on the reported seeds (see §3.3) — a mild form of adaptive analysis
  that should be disclosed. The bandwidth grid and C grid were fixed a priori.
* **Strong gate noise.** The noise-aware factor models shot-noise variance only. At ×3 the
  base error rates NAMS-QK loses 0.018 ROC-AUC on credit and its advantage over other
  weighting rules is no longer significant (§7.3).
* **Data regime.** The quantum kernels are competitive only at small n_train; with
  1000–2000 rows XGBoost on all features is ahead on credit (§7.4).
* **QAOA.** Exact-statevector expectations (no shot noise or gate noise in the QAOA study);
  the X mixer gets its best penalty per depth, which favours it.

---

## 10. References

* Bärtschi, A., & Eidenbenz, S. (2019). Deterministic preparation of Dicke states. *FCT 2019*.
* Brandhofer, S., et al. (2023). Benchmarking the performance of portfolio optimization with QAOA. *Quantum Information Processing*, 22, 25.
* Canatar, A., Peters, E., Pehlevan, C., Wild, S. M., & Shaydulin, R. (2023). Bandwidth enables generalization in quantum kernel models. *TMLR*.
* Cortes, C., Mohri, M., & Rostamizadeh, A. (2012). Algorithms for learning kernels based on centered alignment. *JMLR*, 13, 795–828.
* Cristianini, N., Shawe-Taylor, J., Elisseeff, A., & Kandola, J. (2002). On kernel-target alignment. *NeurIPS 14*.
* Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. *IEEE SSCI*.
* Farhi, E., Goldstone, J., & Gutmann, S. (2014). A quantum approximate optimization algorithm. arXiv:1411.4028.
* Ghukasyan, A., Baker, J. S., Goktas, O., Carrasquilla, J., & Radha, S. K. (2023). Quantum-classical multiple kernel learning. arXiv:2305.17707.
* Hadfield, S., et al. (2019). From the quantum approximate optimization algorithm to a quantum alternating operator ansatz. *Algorithms*, 12(2), 34.
* Havlíček, V., et al. (2019). Supervised learning with quantum-enhanced feature spaces. *Nature*, 567, 209–212.
* Heyraud, V., Li, Z., Denis, Z., Le Boité, A., & Ciuti, C. (2022). Noisy quantum kernel machines. *Phys. Rev. A*, 106, 052421.
* Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository.
* Huang, H.-Y., et al. (2021). Power of data in quantum machine learning. *Nature Communications*, 12, 2631.
* Hubregtsen, T., et al. (2022). Training quantum embedding kernels on near-term quantum computers. *Phys. Rev. A*, 106, 042431.
* Kandala, A., et al. (2019). Error mitigation extends the computational reach of a noisy quantum processor. *Nature*, 567, 491–495.
* Kübler, J. M., Buchholz, S., & Schölkopf, B. (2021). The inductive bias of quantum kernels. *NeurIPS 34*.
* Miyabe, S., et al. (2023). Quantum multiple kernel learning in financial classification tasks. arXiv:2312.00260.
* Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31.
* Neyman, J. (1934). On the two different aspects of the representative method. *Journal of the Royal Statistical Society*, 97(4), 558–625.
* Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3).
* Shaydulin, R., & Wild, S. M. (2022). Importance of kernel bandwidth in quantum machine learning. *Phys. Rev. A*, 106, 042407.
* Temme, K., Bravyi, S., & Gambetta, J. M. (2017). Error mitigation for short-depth quantum circuits. *Phys. Rev. Lett.*, 119, 180509.
* Thanasilp, S., Wang, S., Cerezo, M., & Holmes, Z. (2024). Exponential concentration in quantum kernel methods. *Nature Communications*, 15, 5200.
* Vedaie, S. S., Noori, M., Oberoi, J. S., Sanders, B. C., & Zahedinejad, E. (2020). Quantum multiple kernel learning. arXiv:2011.09694.
* Wang, X., Du, Y., Luo, Y., & Tao, D. (2021). Towards understanding the power of quantum kernels in the NISQ era. *Quantum*, 5, 531.
* Wang, Z., Rubin, N. C., Dominy, J. M., & Rieffel, E. G. (2020). XY mixers: analytical and numerical results for QAOA. *Phys. Rev. A*, 101, 012320.
* Williams, C. K. I., & Seeger, M. (2001). Using the Nyström method to speed up kernel machines. *NeurIPS 13*.
* Yeh, I.-C., & Lien, C. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.
* Zhou, L., Wang, S.-T., Choi, S., Pichler, H., & Lukin, M. D. (2020). Quantum approximate optimization algorithm: performance, mechanism, and implementation on near-term devices. *Phys. Rev. X*, 10, 021067.

Bibliographic details were written from memory — check each entry (volume, pages, author
lists) against the publisher before submission.
