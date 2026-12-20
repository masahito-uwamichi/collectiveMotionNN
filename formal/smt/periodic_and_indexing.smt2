; ============================================================================
; SMT-LIB2 Formal Verification Conditions for collectiveMotionNN
; Compatible with Z3 / CVC5 (SMT-LIB v2.6)
;
; Covers:
;   VC-1: Periodic Minimum-Image Convention range invariant (-L/2, L/2]
;   VC-2: Periodic Minimum-Image cut-locus anti-symmetry violation witness
;         (proves dx_MIC(a, b) = dx_MIC(b, a) = +L/2 when a - b = L/2)
;   VC-3: Regularized norm_dr symmetry under sign flip (-dr vs +dr)
;   VC-4: Batch node-ID range partition & edge2batchNumEdges index safety
;   VC-5: myDataset (batch, t) <-> linear index bijection & delayTruth bounds
;   VC-6: Mixed-species celltype particle count conservation (sum N_ct = N)
; ============================================================================

; ----------------------------------------------------------------------------
; VC-1: Periodic Minimum-Image Convention Range Invariant
; Implementation (utils.py:33-34):
;   u  = remainder(r_target - r_zero, L)   where 0 <= u < L
;   dr = u - (if u > L/2 then L else 0)
; Claim: L > 0 /\ 0 <= u < L  ==>  -L/2 < dr <= L/2
; We check UNSAT of the negation.
; ----------------------------------------------------------------------------
(push)
(set-logic QF_LRA)
(declare-const L Real)
(declare-const u Real)
(declare-const dr Real)

(assert (> L 0.0))
(assert (and (<= 0.0 u) (< u L)))
(assert (= dr (ite (> u (/ L 2.0)) (- u L) u)))

; Negation of range invariant (-L/2 < dr <= L/2)
(assert (not (and (< (- (/ L 2.0)) dr) (<= dr (/ L 2.0)))))
(check-sat) ; Expected: unsat
(pop)

; ----------------------------------------------------------------------------
; VC-2: Periodic Cut-Locus Asymmetry Witness
; Claim: There exist L > 0, r1, r2 with r1, r2 in [0, L) such that
;        MIC(r1, r2) = MIC(r2, r1) != 0 (breaking Newton's 3rd law on cut locus)
; We check SAT (expecting a concrete witness such as r1 - r2 = L/2).
; ----------------------------------------------------------------------------
(push)
(set-logic QF_LRA)
(declare-const L Real)
(declare-const r1 Real)
(declare-const r2 Real)
(declare-const u12 Real)
(declare-const u21 Real)
(declare-const dr12 Real)
(declare-const dr21 Real)

(assert (= L 20.0))
(assert (and (<= 0.0 r1) (< r1 L)))
(assert (and (<= 0.0 r2) (< r2 L)))

; Exact remainder for r1, r2 in [0, L)
(assert (= u12 (ite (>= (- r1 r2) 0.0) (- r1 r2) (+ (- r1 r2) L))))
(assert (= u21 (ite (>= (- r2 r1) 0.0) (- r2 r1) (+ (- r2 r1) L))))
(assert (= dr12 (ite (> u12 (/ L 2.0)) (- u12 L) u12)))
(assert (= dr21 (ite (> u21 (/ L 2.0)) (- u21 L) u21)))

; Violation of anti-symmetry dr12 + dr21 = 0
(assert (not (= (+ dr12 dr21) 0.0)))
(check-sat) ; Expected: sat (witness: |r1 - r2| = 10.0, dr12 = dr21 = +10.0)
(pop)

; ----------------------------------------------------------------------------
; VC-3: Regularized norm_dr Component Square Symmetry (sample_modules.py:139)
; clamp(x, eps) = if (x > eps or x < -eps) then x else eps
; Claim: eps > 0 ==> clamp(x, eps)^2 = clamp(-x, eps)^2 for all real x.
; ----------------------------------------------------------------------------
(push)
(set-logic QF_NRA)
(declare-const x Real)
(declare-const eps Real)
(declare-const cx Real)
(declare-const cmx Real)

(assert (> eps 0.0))
(assert (= cx  (ite (or (> x eps) (< x (- eps))) x eps)))
(assert (= cmx (ite (or (> (- x) eps) (< (- x) (- eps))) (- x) eps)))

; Negation of squared symmetry
(assert (not (= (* cx cx) (* cmx cmx))))
(check-sat) ; Expected: unsat
(pop)

; ----------------------------------------------------------------------------
; VC-4: Batch Node-ID Range Partition & edge2batchNumEdges (3-batch instance)
; Implementation (graph_utils.py:8-10, 35-38):
;   nodeID_ends = cumsum(bnn) = [n0, n0+n1, n0+n1+n2]
;   batchID(u)  = count(u >= nodeID_ends)
; Claim: For any u in [S_b, E_b), batchID(u) = b (exact batch recovery).
; ----------------------------------------------------------------------------
(push)
(set-logic QF_LIA)
(declare-const n0 Int)
(declare-const n1 Int)
(declare-const n2 Int)
(declare-const u Int)
(declare-const b Int)
(declare-const computed_b Int)

(assert (and (> n0 0) (> n1 0) (> n2 0)))
(assert (or
    (and (= b 0) (<= 0 u) (< u n0))
    (and (= b 1) (<= n0 u) (< u (+ n0 n1)))
    (and (= b 2) (<= (+ n0 n1) u) (< u (+ n0 n1 n2)))
))

(assert (= computed_b
    (+ (ite (>= u n0) 1 0)
       (ite (>= u (+ n0 n1)) 1 0)
       (ite (>= u (+ n0 n1 n2)) 1 0))))

; Negation of exact batch ID recovery
(assert (not (= computed_b b)))
(check-sat) ; Expected: unsat
(pop)

; ----------------------------------------------------------------------------
; VC-5: myDataset Index Bijection & delayTruth Bounds Safety
; Implementation (springPotentialModel.py:293-318, multitypedCollectiveMotion_utils.py:124-152):
;   t_max = N_t - (1 + delayTruth) + 1 = N_t - delayTruth
;   len   = t_max * N_batch
;   (batch, t) = divmod(idx, t_max)
; Claim: For 0 <= idx < len, 0 <= batch < N_batch, 0 <= t < t_max,
;        t + delayTruth < N_t, and batch * t_max + t = idx.
; ----------------------------------------------------------------------------
(push)
(set-logic QF_NIA)
(declare-const N_t Int)
(declare-const N_batch Int)
(declare-const delayTruth Int)
(declare-const t_max Int)
(declare-const total_len Int)
(declare-const idx Int)
(declare-const batch Int)
(declare-const t Int)

(assert (>= delayTruth 1))
(assert (> N_t delayTruth))
(assert (>= N_batch 1))
(assert (= t_max (- N_t delayTruth)))
(assert (= total_len (* t_max N_batch)))

(assert (and (<= 0 idx) (< idx total_len)))
(assert (= batch (div idx t_max)))
(assert (= t (mod idx t_max)))

; Negation of bounds + bijection safety
(assert (not (and
    (<= 0 batch) (< batch N_batch)
    (<= 0 t) (< t t_max)
    (< (+ t delayTruth) N_t)
    (= (+ (* batch t_max) t) idx)
)))
(check-sat) ; Expected: unsat
(pop)

; ----------------------------------------------------------------------------
; VC-6: Cell-type Particle Count Conservation (2-species instance)
; Implementation (multitypedCollectiveMotion_nonParametricODE2Dsym_clarified.py:301-303):
;   n0 = floor(r0 * N)
;   n1 = N - n0
; Claim: For N >= 1 and 0 <= n0 <= N, n0 + n1 = N and n0 >= 0 /\ n1 >= 0.
; ----------------------------------------------------------------------------
(push)
(set-logic QF_LIA)
(declare-const N Int)
(declare-const n0 Int)
(declare-const n1 Int)

(assert (>= N 1))
(assert (and (<= 0 n0) (<= n0 N)))
(assert (= n1 (- N n0)))

(assert (not (and (= (+ n0 n1) N) (>= n0 0) (>= n1 0))))
(check-sat) ; Expected: unsat
(pop)
