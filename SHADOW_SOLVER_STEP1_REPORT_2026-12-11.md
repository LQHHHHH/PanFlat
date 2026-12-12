# Step 1 Shadow Solver Report: Two-Path Alignment with Tandem-Repeat Transitions (2026-12-11)

## 1. Scope & Non-Interference Guarantee
- **Deliverable**: Standalone shadow solver (`panflat/local_sv_solver.py`) + unit/fuzz verification suite (`tests/unit/test_local_sv_shadow_solver.py`) + corpus-wide telemetry & diff adjudication across all `852` chromosome pipeline builds (`684` pytest tests: in-process unit builds + subprocess E2E CLI builds).
- **Production invariance**: Zero production `panflat build` outputs were altered in Step 1 (`panflat/linearizer.py` does not call `panflat/local_sv_solver.py`; all `684` tests pass).
- **Deferred to Step 2 / Step 3**:
  - *Step 2*: Atomic competition-window takeover in Stage 6c/6d after adjudicating the items in Section 5 below.
  - *Step 3*: Phased retirement of `claimed_b_span` / `claimed_br_span` first, followed by retirement of Stage 4 `_detect_boundary_absorbed_cnvs_for_fragment` once parity holds.

---

## 2. Formal Event-Selection & Event-Level Ambiguity Specification

Given an atomic evidence-competition window between shared unique backbone anchors `(anc_l, anc_r)` with reference slice $B[0..m)$ (global reference rank offset $r_0 = \text{anc\_l} + 1$, bp offset $\text{bp}_0$) and contig branch slice $Q[0..n)$:

### 2.1 Valid Transitions & Exact Partition (Single-Consumption Invariant)
Every valid alignment path $\pi = (e_1, \dots, e_L)$ is a monotonic partition from $(0, 0)$ to $(m, n)$ where every reference step $B[i]$ and every branch step $Q[j]$ is consumed **at most once** by a matched transition (or emitted once as `DEL` / `INS`):

| Transition | Span | Eligibility | Base 6-Tuple Score $\mathbf{s}(e) = (S_1, S_2, S_3, S_4, S_5, S_6)$ |
| :--- | :--- | :--- | :--- |
| `STEP_MATCH` | $(i, j) \to (i+1, j+1)$ | Full steps, $\text{nid}_B = \text{nid}_Q$, $\text{ori}_B = \text{ori}_Q$ | $(2\ell, \ell, 0, 0, 0, 0)$ |
| `INV_STEP_MATCH` | $(i, j) \to (i+1, j+1)$ | Full steps, $\text{nid}_B = \text{nid}_Q$, $\text{ori}_B \ne \text{ori}_Q$ | $(0, 0, 2\ell, 0, 0, 0)$ |
| `TANDEM_CNV` | $(i_1, j_1) \to (i_2, j_2)$ | Primitive periods $(R_B, k_{\text{ref}})$ on $B[i_1:i_2]$ and $(R_Q, k_{\text{alt}})$ on $Q[j_1:j_2]$ with $\text{canon}(R_B)=\text{canon}(R_Q)$, $k_{\text{ref}} \ne k_{\text{alt}}$, $\max(k_{\text{ref}}, k_{\text{alt}}) \ge 2$, $R_B = R_Q$ whenever $\min(k_{\text{ref}}, k_{\text{alt}})=1$, $B[i_1:i_2]$ period-maximal on $B$, and no orphaned split copy of $\text{nids}(R_B)$ on $Q$ where $B$ has $0$ remaining copies | $((k_{\text{ref}}+k_{\text{alt}})\ell_U, \min(k_{\text{ref}},k_{\text{alt}})\ell_U, 0, 0, (k_{\text{ref}}+k_{\text{alt}})\ell_U, -1)$ |
| `HOMOLOG_BLOCK` | $(i_1, j_1) \to (i_2, j_2)$ | $1 \le i_2-i_1, j_2-j_1 \le 4$, disjoint node IDs, 1-to-1 sequence coverage $c_{\text{bp}} \ge \min(19, |B|)$ via `covered_ref_intervals_from_branch`, boundary-tight on both $B$ and $Q$ | $(0, 0, 0, 2c_{\text{bp}}, 0, -(1 + n_{\text{rem}}))$ |
| `DEL` | $(i, j) \to (i+1, j)$ | Mode $\ne 2$ (canonical `DEL`-before-`INS` gap ordering eliminates trivial `DEL`/`INS` swap duplicates) | $(0, 0, 0, 0, 0, -1)$ on entering `DEL` run, else $\mathbf{0}$ |
| `INS` | $(i, j) \to (i, j+1)$ | Any mode $\to$ Mode $2$ | $(0, 0, 0, 0, 0, -1)$ on entering `INS` run, else $\mathbf{0}$ |

Additionally, unconsumed `DEL` reference bases and unconsumed `INS` branch bases (strictly locking all bases already consumed by `STEP_MATCH`, `TANDEM_CNV`, `INV_STEP_MATCH`, or `HOMOLOG_BLOCK`) pass through a 1-to-1 residual transposition check (`covered_ref_intervals_from_branch` with `r_used_init` / `q_used_init`) so local non-monotonic block swaps (`[A+, B+] -> [B+, A+]`, `AltSwapRep#1`) do not emit false deletions while never double-counting tandem-repeat copies.

### 2.2 Selected Priority Rules
1. **Graph-Path Tandem Priority ($S_1 > S_4$)**: Graph-token matches (`STEP_MATCH` and `TANDEM_CNV`, scored in $S_1$) strictly outrank cross-node sequence homology (`HOMOLOG_BLOCK`, scored in $S_4$).
   - `Ref = L D U R -> Alt = L U U R` with $\text{seq}(D) = \text{seq}(U)$: emits **`DEL(D)` + `CNV(U: 1 -> 2)`** (both copies of `U` on `Alt` are explained by graph-path tandem expansion of `U`; neither copy is double-counted to cancel `DEL(D)`).
   - `Ref = L D U R -> Alt = L X U R` with $\text{seq}(X) = \text{seq}(D)$ ($X \ne U$): `U` matches `STEP_MATCH` and $D \leftrightarrow X$ matches `HOMOLOG_BLOCK`, emitting **`0 DEL, 0 CNV`**.
2. **1-to-1 Baseline Conservation ($S_2$)**: Among equal-$S_1$ paths, maximizing $\sum \min(k_{\text{ref}}, k_{\text{alt}})\ell_U + \ell_{\text{match}}$ prevents over-collapsing two separate reference loci into one array (e.g. `U A U -> U U U` aligns as `1->2 + DEL(A) + 1->1` rather than `1->3 + DEL(A, U)`).
3. **Coalesced Tandem Explanation ($S_5$) & Parsimony ($S_6$)**: Prefer explaining contiguous periodic runs as a single `TANDEM_CNV` rather than `STEP_MATCH + DEL/INS` when total matched bp tie, and minimize total SV/indel blocks.

### 2.3 Event-Level (Locus-Projected) Ambiguity Rule
Let $\Pi^* = \{\pi : \mathbf{s}(\pi) = \mathbf{s}^*\}$ be the set of all tied optimal paths in optimal sub-DAG $G^*$:
- **CNV at locus $L = (r_{\text{lo}}, r_{\text{hi}}, U_{\text{canon}})$**:
  - Unambiguous copy number $k_{\text{alt}}$ iff $\forall \pi \in \Pi^*$, $\pi$ projects to the same copy number $k_{\text{alt}}$ at $L$ (even when $|\Pi^*| > 1$ due to unrelated ties elsewhere in the window, e.g. `D1 D2 U -> X U U` with $\text{seq}(D_1)=\text{seq}(D_2)=\text{seq}(X)$ has $|\Pi^*|=2$ but unambiguously calls `CNV(U) = 2`).
  - Ambiguous (`.` in multi-sample genotyping) iff $\exists \pi_1, \pi_2 \in \Pi^*$ that disagree on $L$'s copy number or attribution (e.g. `U A U -> U U U` calls `DEL(A)` unambiguously while marking both `U` CNV loci `.`).
- **DEL intervals**:
  - Unambiguous iff every $\pi \in \Pi^*$ yields the identical set of merged `>= min_sv_len` deletion intervals $\mathcal{D}(\pi)$; otherwise only $\bigcap_{\pi \in \Pi^*} \mathcal{D}(\pi)$ is emitted and conflicting intervals mark the window `has_del_ambiguity = True` (`.`).

---

## 3. Tier A (`<= 8`-Step Brute-Force Oracle) & Replay Verification

1. **Zero-KMP Exhaustive Oracle (`solve_window_exhaustive_oracle`)**:
   - Independently enumerates all periodic sub-intervals by direct slice multiplication (`toks[:p] * k == toks`) and explores every valid canonical path by recursive DFS without KMP tables or DP state pruning.
   - **Unit & Randomized Fuzz Parity**: `100%` exact parity between Tier A and Tier B (`solve_window_dag`) across `19` curated canonical/adversarial motifs + `250` randomized multi-copy/homolog/inversion trials (`0..6` steps per side) in `tests/unit/test_local_sv_shadow_solver.py`.
   - **Live Corpus Oracle Parity**: Across the `852`-build corpus scan (`<= 2,000`-step chromosomes enabled for live oracle cross-check), **`2,267` windows** with $m, n \le 8$ were simultaneously solved by both Tier A and Tier B with **`0` discrepancies** in optimal score, CNV calls, CNV ambiguity, DEL intervals, or DEL ambiguity.
2. **Replay & Single-Consumption Verification**:
   - Across all **`6,014 / 6,014` solved windows** in the `852`-build corpus:
     - `single_consumption_verified = True` on **`6,014 / 6,014` (100.00%)**.
     - `replay_verified = True` (reconstructing `spell_steps(Q)` base-for-base from `B` + path transitions, including cyclic rotations `rot_shift`) on **`6,014 / 6,014` (100.00%)**.

---

## 4. Empirical Window Telemetry & `< 64`-Step Hypothesis Check

### 4.1 Corpus-Wide Window Distributions (`852` Builds, `2,404` Contigs, `6,036` Windows)

| Metric | p50 | p90 | p95 | p99 | p99.5 | Max (non-stress / all) | Total / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Reference steps $m$ | `1.0` | `1.0` | `2.0` | `4.0` | `6.0` | `6` / `902` | `99.54%` have $\max(m,n) \le 8$ |
| Branch steps $n$ | `0.0` | `2.0` | `3.0` | `5.0` | `7.0` | `12` / `902` | `6` windows in `9..16`, `0` in `17..64` |
| $\max(m, n)$ steps | `1.0` | `2.0` | `3.0` | `6.0` | `7.8` | `12` / `902` | `6,014` ($\le 64$, `99.64%`), `22` ($> 64$, `0.36%`) |
| Candidate DAG edges | `1` | `4` | `7` | `40` | `69` | `196` | `17,715` edges across `6,014` solved windows |
| Homolog align time (ms) | `0.001` | `0.019` | `0.046` | `0.448` | `0.580` | `89.44` | `919.8 ms` cumulative across all `852` builds |
| Total window solve (ms) | `0.009` | `0.073` | `0.130` | `0.805` | `0.985` | `96.55` | `1,095.3 ms` (`1.10 s`) cumulative across `852` builds |
| Tied optimal paths $|\Pi^*|$ | `1` | `1` | `1` | `1` | `1` | `5` | Only `31 / 6,014` (`0.52%`) windows have $|\Pi^*| > 1$ |

### 4.2 Synthetic Stress Scaling up to the `64 x 64` Ceiling
Because natural and E2E test windows jump directly from `12` steps to explicit mega-repeat stress fixtures (`100` and `453..902` steps), we also benchmarked dense two-array + SNP-homolog windows (`U1^(L/2) U2^(L/2)` vs `U1^(L/2+2) H1_snp U2^(L/2-3)`) up to `64 x 64`:

| Window Size | Candidate Edges | Homolog Align (ms) | Total Solve (ms) | Replay & Single-Consumption |
| :---: | :---: | :---: | :---: | :---: |
| `8 x 8` | `181` | `8.79` | `10.82` | `100% True` |
| `16 x 16` | `681` | `23.90` | `27.68` | `100% True` |
| `32 x 32` | `2,641` | `35.41` | `62.27` | `100% True` |
| `48 x 48` | `5,881` | `49.43` | `160.65` | `100% True` |
| `64 x 64` | `10,401` | `64.77` | `398.49` | `100% True` |

### 4.3 Analysis of the `22` Fallback Windows (`0.36%` of Windows, `24` Events Inside Fallback Windows)
Every one of the `22` fallback windows (`step_limit(>64)`) comes from **3 synthetic stress tests**:
1. **`T2` mega-repeat WLCS stress test** (`8` builds, `453x453` to `902x902` steps, `8` events) & **`U1` alternating mega-repeat stress test** (`10` builds, `635x636` to `638x637` steps, `12` events): explicitly engineered to exceed `_WLCS_DP_CELL_LIMIT = 200,000` (`m * n > 200,000`) and test the `O(N log N)` sparse LIS / RLE / linear fallback paths. Atomic competition-window fallback to the existing `O(N log N)` solver is the exact desired behavior here.
2. **`audit_4_1` wide 100-step backbone replacement** (`4` builds, `100 x 1` steps, `4` DEL events): `100` deleted reference steps vs `1` inserted branch step (`(m+1)*(n+1) = 202` cells!).
   - *Step 2 tuning recommendation*: Gate the fast DAG solver on **`m * n <= 4,096` and `max(m, n) <= 128`** (with `max_homolog_block_steps = 4`) rather than `max(m, n) <= 64`. That solves asymmetric `100 x 1` wide deletions natively in `< 1 ms` while still routing `453 x 453` mega-repeats cleanly to atomic fallback.

---

## 5. Complete Categorized Adjudication of Production vs Shadow Differences

Across **`852` builds** (`830` non-fallback builds compared event-by-event, plus `22` builds containing $\ge 1$ fallback window):
- **`798 / 830` compared non-fallback builds (`96.14%`)** have **100% identical CNV + DEL loci and genotypes** (`32 / 830` have diffs; `22` builds contain fallback windows).
- **`825 / 830` compared non-fallback builds (`99.40%`)** have **100% identical CNV loci, canonical units, `k_ref`, and multi-sample CNV genotypes** (`5 / 830` have CNV diffs; `22` builds contain fallback windows), matching across all Rounds 3–6 regression suites (`T1`, `U2`, `V1`, `W1`), cyclic rotations `(b+,a+)*3 -> (a+,b+)*5`, `(a+,b+,c+)*2 -> 3 -> 4`, split arrays `U -> U X U U`, opposite orientations `R+ R+ -> R+ X R-`, and ambiguous multi-locus repeats `U A U -> U U U`.
- **Every `DEL` carrier (`'1'`) and every single-locus `DEL [ref_start, ref_end)` coordinate** matches across all non-multi-repeat builds; the `32` builds with diffs partition cleanly into **4 adjudicable categories** with **zero shadow regressions**:

### Category A — Multi-Repeat Competition Windows (`5` builds / `3` unique graphs: `r1_aabb`, `dual_cnv`, `f13_05`)
- **Pattern**: Two adjacent tandem arrays share one non-unique window without an intervening unique anchor:
  1. `r1_aabb` (`Ref = L A A B B R -> Alt = L A B B R`, `2` builds): Production's whole-window `detect_primitive_period` fails on `A A B B` and emits `DEL(A) [160, 240)`. Shadow emits **`CNV(A+: 2 -> 1) [80, 240)`** and `0 DEL`.
  2. `dual_cnv` (`Ref = L A A B B R -> Alt = L A A A B R`, `2` builds): Production emits `DEL(B) [240, 320)` + `INS(A)`. Shadow emits **`CNV(A+: 2 -> 3) [80, 240)` + `CNV(B+: 2 -> 1) [240, 400)`** and `0 DEL`.
  3. `test_f13_05_inconsistent_periods_do_not_emit_cnv` (`Ref = n1 u1^3 u2^2 n2 -> Alt1 = n1 u1^2 u2^3 n2`, `1` build): Production emits `DEL(u1) [320, 380)` + `INS(u2)`. Shadow emits **`CNV(u1+: 3 -> 2) [200, 380)` + `CNV(u2+: 2 -> 3) [380, 500)`**.
- **Step 2 Adjudication Note**: Biological/graph truth clearly favors sub-interval `CNV` decomposition, **but** E2E test `test_f13_05_inconsistent_periods_do_not_emit_cnv` (`tests/e2e/test_tier1_features.py:1539`) and `test_round2_p1_shared_node_copy_loss_emits_del` (`r1_aabb`) currently assert the legacy whole-window behavior (`0 CNV` / `1 DEL`). Adopting sub-interval CNVs in Step 2 requires an explicit spec sign-off to update those two test expectations (whereas truly non-periodic replacements like `u1^3 -> u2^2` continue to emit `0 CNV` in both solvers).

### Category B — Newly Uncovered Production P1: Duplicate `DEL` Rows & False `'0'` Carrier Loss Across Anchor Groups (`4` builds / `2` unique graphs: `audit_4_1`, `dup_del`)
- **Pattern**: On `Ref = A D1 M1 U ...`, `AltSubPureDel#1 = [A, M1, U, ...]` deletes `D1` `[150, 250)` inside anchor group `G(0, 2)`, while `AltSubRep0DelFail#1 = [A, M1_snp, U, ...]` also deletes `D1` `[150, 250)` (with a 1-bp SNP on `M1`) inside anchor group `G(0, 3)`.
- **Production Bug**: Stage 6c emits `DEL` independently per anchor group `G(a, b)` without cross-group coordinate deduplication, producing **two duplicate `DEL [150, 250)` rows** in `sv.tsv`, and on the `G(0, 3)` row `_contig_covers_anchor_pair(AltSubPureDel, 0, 3)` returns `True`, **falsely genotyping `AltSubPureDel#1 = '0'` ("no deletion at `[150, 250)`") even though `AltSubPureDel#1` deleted `[150, 250)`**!
- **Shadow Behavior**: Unifies `DEL [150, 250)` across the chromosome into **1 row** with both carriers `AltSubPureDel#1 = '1'` and `AltSubRep0DelFail#1 = '1'`, and `AltSubIns#1 = '0'`, `AltSubRep0Ok#1 = '0'`, `AltWide#1 = '.'`. (Unconditional P1 fix for Step 2.)

### Category C — Production Anchor-Group-Coupled False Missing `'.'` $\to$ Shadow `'0'` on Disjoint Deletions (`10` haplotype cells across `5` builds: `t1_t2_t3`, `t1_two_partial`, `audit_4_1`)
- **Pattern**: Two haplotypes carry **completely disjoint** deletions at adjacent loci (e.g. `t1_t2_t3`: `HapDel = [11+, 13+, 14+]` deletes `12+` `[200, 400)` while `HapRep = [11+, 12+, 16+, 14+]` retains `12+` intact and replaces `13+` `[400, 600)`).
- **Difference**: Production checks `_contig_covers_anchor_pair(HapRep, 0, 2)` and emits `HapRep = '.'` on `DEL [200, 400)` solely because right flank `13+` (`rank 2`) was replaced, even though `HapRep` carries `11+` and `12+` (`[200, 400)`) intact as exact anchors. Shadow verifies `100%` sequence preservation across `[200, 400)` inside valid outer forward flanks `(0, 3)` and genotypes `HapRep = '0'`.

### Category D — Overlapping Distinct-Span `DEL` Non-Carrier Policy (`53` haplotype cells `'0'` $\to$ `'.'` across `23` builds: `f18`, `m3m4_05`, `dedup_2`, `rf06`, `rf07`, `module_b`, `rf2_ins`, `rf2_wave1/2/3`, `audit_4_1`)
- **Pattern**: Two haplotypes carry **overlapping but non-identical** `>= min_sv_len` deletions, e.g. `AltWide` deletes `[100, 300)` (`G(0, 3)`) while `AltSub` deletes `[100, 200)`.
- **Production Asymmetry**:
  1. If `AltSub` is in `G(0, 2)` (exact node at `[200, 300)`), production marks `AltWide = '.'` on `DEL [100, 200)`, but marks `AltSub = '0'` on `DEL [100, 300)`.
  2. Yet if `AltSub` has a **1-bp SNP** in `[200, 300)` (`gb2` in `test_rf2_ins_genotyping`, `rf06`, `rf07`, `module_b`, `rf2_wave1/2`), `AltSub` moves into `G(0, 3)`, and production flips `AltWide` from `'.'` to **`'0'`** on `DEL [100, 200)` — **claiming `AltWide` is reference-like (`'0'`) at `[100, 200)` even though `AltWide` completely deleted `[100, 300)`!**
- **Shadow Behavior**: Invariant to 1-bp SNPs and anchor-group boundaries — any non-carrier haplotype carrying a conflicting `>= min_sv_len` SV deletion/contraction/inversion overlapping `[ds, de)` is consistently genotyped `'.'` (spanning/conflicting deletion allele), while `< min_sv_len` micro-indels/SNPs preserving `[ds, de)` are genotyped `'0'`.
