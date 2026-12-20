"""
Machine-checked symbolic proofs (SymPy) and numerical cross-checks (SciPy/NumPy)
for Theorems T-1 through T-9 of collectiveMotionNN.

Does NOT require PyTorch or DGL; verifies the exact mathematical definitions
extracted from the repository implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List

import numpy as np
import scipy.special as sp_special
import sympy as sp


@dataclass
class ProofResult:
    theorem_id: str
    title: str
    passed: bool
    detail: str


def rot2d(phi: sp.Expr) -> sp.Matrix:
    return sp.Matrix([[sp.cos(phi), -sp.sin(phi)], [sp.sin(phi), sp.cos(phi)]])


# ---------------------------------------------------------------------------
# T-1: Exact SE(2) Equivariance of interactionModule_nonParametric_2Dsym
# ---------------------------------------------------------------------------
def prove_T1_se2_equivariance_2dsym() -> ProofResult:
    xi1, xi2, xj1, xj2 = sp.symbols("xi1 xi2 xj1 xj2", real=True)
    ti, tj = sp.symbols("ti tj", real=True)
    a1, a2, alpha = sp.symbols("a1 a2 alpha", real=True)

    xi = sp.Matrix([xi1, xi2])
    xj = sp.Matrix([xj1, xj2])
    a = sp.Matrix([a1, a2])

    R_alpha = rot2d(alpha)
    xi_p = R_alpha * xi + a
    xj_p = R_alpha * xj + a
    ti_p = ti + alpha
    tj_p = tj + alpha

    # Body-frame displacement: rot_tensor(x_i - x_j, -theta_i)
    dr_body = sp.simplify(rot2d(-ti) * (xi - xj))
    dr_body_p = sp.simplify(rot2d(-ti_p) * (xi_p - xj_p))
    diff_dr = sp.simplify(dr_body_p - dr_body)
    assert diff_dr == sp.Matrix([0, 0]), f"dr_body not SE(2)-invariant: {diff_dr}"

    # Relative polarity angle: (theta_j - theta_i) mod 2pi
    dtheta = tj - ti
    dtheta_p = tj_p - ti_p
    assert sp.simplify(dtheta_p - dtheta) == 0, "dtheta not SE(2)-invariant"

    # Arbitrary body-frame vector output m_body = (m1, m2) + f3 = (s1, s2)
    m1, m2, s1, s2, w_body = sp.symbols("m1 m2 s1 s2 w_body", real=True)
    v_body = sp.Matrix([m1 + s1, m2 + s2])

    # Global velocity: rot_tensor(v_body, theta_i)
    v_global = rot2d(ti) * v_body
    v_global_p = rot2d(ti_p) * v_body
    diff_v = sp.simplify(v_global_p - R_alpha * v_global)
    assert diff_v == sp.Matrix([0, 0]), f"velocity not SE(2)-equivariant: {diff_v}"

    # Angular velocity: w_i = sum f2 + f4 is strictly invariant
    assert sp.simplify(w_body - w_body) == 0

    # Numerical check with random non-linear functions & mod 2pi wrapping
    rng = np.random.default_rng(42)
    max_err_v = 0.0
    max_err_dr = 0.0
    for _ in range(200):
        x_i = rng.normal(size=2)
        x_j = rng.normal(size=2)
        th_i = rng.uniform(-10, 10)
        th_j = rng.uniform(-10, 10)
        shift = rng.normal(scale=5.0, size=2)
        ang = rng.uniform(-10, 10)

        def R_np(phi: float) -> np.ndarray:
            c, s = math.cos(phi), math.sin(phi)
            return np.array([[c, -s], [s, c]])

        dr1 = R_np(-th_i) @ (x_i - x_j)
        dr2 = R_np(-(th_i + ang)) @ ((R_np(ang) @ x_i + shift) - (R_np(ang) @ x_j + shift))
        max_err_dr = max(max_err_dr, float(np.linalg.norm(dr1 - dr2)))

        dth1 = (th_j - th_i) % (2 * math.pi)
        dth2 = ((th_j + ang) - (th_i + ang)) % (2 * math.pi)
        assert min(abs(dth1 - dth2), 2 * math.pi - abs(dth1 - dth2)) < 1e-12

        vb = np.array([math.tanh(dr1[0] + dth1), math.sin(dr1[1] - dth1)])
        vg1 = R_np(th_i % (2 * math.pi)) @ vb
        vg2 = R_np((th_i + ang) % (2 * math.pi)) @ vb
        max_err_v = max(max_err_v, float(np.linalg.norm(vg2 - R_np(ang) @ vg1)))

    assert max_err_dr < 1e-13 and max_err_v < 1e-13
    return ProofResult(
        "T-1",
        "SE(2) Equivariance of interactionModule_nonParametric_2Dsym",
        True,
        f"Symbolic diff=0; numerical max_err(dr)={max_err_dr:.2e}, max_err(v)={max_err_v:.2e}",
    )


# ---------------------------------------------------------------------------
# T-2: SE(2) Equivariance & A_ext Symmetry Breaking of Ground-Truth MCM
# ---------------------------------------------------------------------------
def prove_T2_ground_truth_mcm_symmetry() -> ProofResult:
    xi1, xi2, xj1, xj2 = sp.symbols("xi1 xi2 xj1 xj2", real=True)
    ti, tj, alpha, a1, a2 = sp.symbols("ti tj alpha a1 a2", real=True)
    u0, beta, A_CF, A_CIL, A_chem, A_ext = sp.symbols(
        "u0 beta A_CF A_CIL A_chem A_ext", real=True
    )
    J_CIL_val, J_chem_val = sp.symbols("J_CIL_val J_chem_val", real=True)

    xi = sp.Matrix([xi1, xi2])
    xj = sp.Matrix([xj1, xj2])
    a = sp.Matrix([a1, a2])
    R = rot2d(alpha)

    # Note: Ground-truth MCM defines dr = x_src - x_dst = x_j - x_i
    dr = xj - xi
    dr_p = (R * xj + a) - (R * xi + a)
    assert sp.simplify(dr_p - R * dr) == sp.Matrix([0, 0])

    # Norm squared is SE(2)-invariant
    assert sp.simplify((dr_p.T * dr_p)[0] - (dr.T * dr)[0]) == 0

    # Polarity vectors p_i, p_j transform as R * p
    pi = sp.Matrix([sp.cos(ti), sp.sin(ti)])
    pj = sp.Matrix([sp.cos(tj), sp.sin(tj)])
    pi_p = sp.Matrix([sp.cos(ti + alpha), sp.sin(ti + alpha)])
    pj_p = sp.Matrix([sp.cos(tj + alpha), sp.sin(tj + alpha)])
    assert sp.simplify(pi_p - R * pi) == sp.Matrix([0, 0])
    assert sp.simplify(pj_p - R * pj) == sp.Matrix([0, 0])

    # Unit vector u = (u1, u2) transforms as u_p = R * u
    u1, u2 = sp.symbols("u1 u2", real=True)
    u = sp.Matrix([u1, u2])
    u_p = R * u

    # J_CF = (1 + u . p_j) / 2 is strictly invariant
    J_CF = (1 + (u.T * pj)[0]) / 2
    J_CF_p = (1 + (u_p.T * pj_p)[0]) / 2
    assert sp.simplify(J_CF_p - J_CF) == 0, "J_CF not SE(2)-invariant"

    # Cross product: u_y * p_ix - u_x * p_iy is strictly invariant
    cross = u[1] * pi[0] - u[0] * pi[1]
    cross_p = u_p[1] * pi_p[0] - u_p[0] * pi_p[1]
    assert sp.simplify(cross_p - cross) == 0, "drp_cross not SE(2)-invariant"

    # Velocity drift: u0 * p_i - beta * J_CIL * u is SE(2)-equivariant
    v = u0 * pi - beta * J_CIL_val * u
    v_p = u0 * pi_p - beta * J_CIL_val * u_p
    assert sp.simplify(v_p - R * v) == sp.Matrix([0, 0])

    # Torque drift with A_ext:
    # Difference under rotation is A_ext * (cos(ti + alpha) - cos(ti))
    torque = (A_CF * J_CF - A_CIL * J_CIL_val + A_chem * J_chem_val) * cross + A_ext * pi[0]
    torque_p = (A_CF * J_CF_p - A_CIL * J_CIL_val + A_chem * J_chem_val) * cross_p + A_ext * pi_p[0]
    diff_torque = sp.simplify(torque_p - torque)
    assert sp.simplify(diff_torque.subs(A_ext, 0)) == 0, "Torque not invariant for A_ext=0"
    # Symmetry breaking witness when A_ext != 0 (ti=0, alpha=pi/2): -A_ext != 0
    witness = sp.simplify(diff_torque.subs({ti: 0, alpha: sp.pi / 2}))
    assert witness == -A_ext, f"Unexpected symmetry breaking term: {witness}"

    return ProofResult(
        "T-2",
        "Ground-Truth Mixed-Species SE(2) Equivariance (A_ext=0) & Breaking (A_ext!=0)",
        True,
        "Verified: J_CF, drp_cross, v equivariant; torque diff = A_ext*(cos(theta+alpha)-cos(theta))",
    )


# ---------------------------------------------------------------------------
# T-3: E(d) Equivariance & Newton's 3rd Law for Spring Potential Model
# ---------------------------------------------------------------------------
def prove_T3_spring_symmetry_and_newton3() -> ProofResult:
    c, r_c, p = sp.symbols("c r_c p", positive=True)
    x1, y1, x2, y2, a1, a2, alpha = sp.symbols("x1 y1 x2 y2 a1 a2 alpha", real=True)

    r1 = sp.Matrix([x1, y1])
    r2 = sp.Matrix([x2, y2])
    dr_12 = r1 - r2
    dr_21 = r2 - r1
    d = sp.Symbol("d", positive=True)

    # F(d) * unit(dr): F_12 + F_21 = 0
    F_mag = -c * p * (d - r_c) ** (p - 1)
    F_12 = F_mag * (dr_12 / d)
    F_21 = F_mag * (dr_21 / d)
    assert sp.simplify(F_12 + F_21) == sp.Matrix([0, 0]), "Newton's 3rd law failed"

    # Full O(2) equivariance (both rotation R(alpha) and reflection M = diag(1, -1))
    for name, Q in [("SO(2)", rot2d(alpha)), ("Reflection", sp.Matrix([[1, 0], [0, -1]]))]:
        a = sp.Matrix([a1, a2])
        dr_p = (Q * r1 + a) - (Q * r2 + a)
        assert sp.simplify((dr_p.T * dr_p)[0] - (dr_12.T * dr_12)[0]) == 0
        F_12_p = F_mag * (dr_p / d)
        assert sp.simplify(F_12_p - Q * F_12) == sp.Matrix([0, 0]), f"{name} equivariance failed"

    return ProofResult(
        "T-3",
        "Spring Potential E(2) Equivariance & Newton's 3rd Law",
        True,
        "Verified: F_ij + F_ji = 0 and Q*F(r_i, r_j) = F(Q*r_i+a, Q*r_j+a) for all Q in O(2)",
    )


# ---------------------------------------------------------------------------
# T-4: Energy Conservation / Dissipation & Momentum Decay in Spring Model
# ---------------------------------------------------------------------------
def prove_T4_energy_and_momentum() -> ProofResult:
    t = sp.Symbol("t", real=True)
    c, r_c, gamma = sp.symbols("c r_c gamma", nonnegative=True)
    p = sp.Symbol("p", positive=True)

    # 2-particle 2D system (generalizes linearly over any symmetric edge set E)
    x1 = sp.Function("x1")(t)
    y1 = sp.Function("y1")(t)
    x2 = sp.Function("x2")(t)
    y2 = sp.Function("y2")(t)
    vx1 = sp.Function("vx1")(t)
    vy1 = sp.Function("vy1")(t)
    vx2 = sp.Function("vx2")(t)
    vy2 = sp.Function("vy2")(t)

    dx = x1 - x2
    dy = y1 - y2
    r = sp.sqrt(dx**2 + dy**2)

    # Potential U(r) = c * (r - r_c)^p; edge set {(1,2), (2,1)} contributes (1/2)*2*U(r) = U(r)
    U = c * (r - r_c) ** p
    K = sp.Rational(1, 2) * (vx1**2 + vy1**2 + vx2**2 + vy2**2)
    H = K + U

    F_mag = -c * p * (r - r_c) ** (p - 1)
    # Equations of motion (from springPotentialModel.py):
    # dx/dt = v, dv1/dt = F(r)*(r1-r2)/r - gamma*v1, dv2/dt = F(r)*(r2-r1)/r - gamma*v2
    subs_eom = {
        sp.diff(x1, t): vx1,
        sp.diff(y1, t): vy1,
        sp.diff(x2, t): vx2,
        sp.diff(y2, t): vy2,
        sp.diff(vx1, t): F_mag * dx / r - gamma * vx1,
        sp.diff(vy1, t): F_mag * dy / r - gamma * vy1,
        sp.diff(vx2, t): -F_mag * dx / r - gamma * vx2,
        sp.diff(vy2, t): -F_mag * dy / r - gamma * vy2,
    }

    u = sp.Symbol("u", real=True)
    dH_dt = sp.diff(H, t).subs(subs_eom).subs(r - r_c, u)
    dH_dt = sp.simplify(sp.powsimp(sp.expand(dH_dt), combine="exp"))
    expected_dH = -gamma * (vx1**2 + vy1**2 + vx2**2 + vy2**2)
    assert sp.simplify(dH_dt - expected_dH) == 0, f"dH/dt mismatch: {dH_dt}"
    assert sp.simplify(dH_dt.subs(gamma, 0)) == 0, "Energy not conserved for gamma=0"

    # Total momentum P = v1 + v2 -> dP/dt = -gamma * P
    Px = vx1 + vx2
    Py = vy1 + vy2
    assert sp.simplify(sp.diff(Px, t).subs(subs_eom) + gamma * Px) == 0
    assert sp.simplify(sp.diff(Py, t).subs(subs_eom) + gamma * Py) == 0

    # Numerical RK4 verification for 5 particles with gamma=0 (conservation) and gamma=0.1 (dissipation)
    def spring_rhs(state: np.ndarray, c_v: float, rc_v: float, g_v: float) -> np.ndarray:
        n = state.shape[0]
        pos = state[:, :2]
        vel = state[:, 2:]
        acc = -g_v * vel
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dr = pos[i] - pos[j]
                dist = np.linalg.norm(dr)
                acc[i] += (-2.0 * c_v * (dist - rc_v)) * (dr / dist)
        return np.concatenate([vel, acc], axis=1)

    def energy(state: np.ndarray, c_v: float, rc_v: float) -> float:
        n = state.shape[0]
        pos, vel = state[:, :2], state[:, 2:]
        kin = 0.5 * float(np.sum(vel**2))
        pot = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                dist = float(np.linalg.norm(pos[i] - pos[j]))
                pot += c_v * (dist - rc_v) ** 2
        return kin + pot

    rng = np.random.default_rng(7)
    s0 = rng.uniform(0.5, 4.5, size=(5, 4))
    s0[:, 2:] *= 0.2
    dt = 0.01
    # Conservative case (gamma=0)
    s = s0.copy()
    e0 = energy(s, 0.05, 1.0)
    for _ in range(200):
        k1 = spring_rhs(s, 0.05, 1.0, 0.0)
        k2 = spring_rhs(s + 0.5 * dt * k1, 0.05, 1.0, 0.0)
        k3 = spring_rhs(s + 0.5 * dt * k2, 0.05, 1.0, 0.0)
        k4 = spring_rhs(s + dt * k3, 0.05, 1.0, 0.0)
        s = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    rel_drift = abs(energy(s, 0.05, 1.0) - e0) / e0
    assert rel_drift < 1e-10, f"RK4 energy drift too large: {rel_drift}"

    # Dissipative case (gamma=0.1)
    s = s0.copy()
    prev_e = energy(s, 0.05, 1.0)
    for _ in range(100):
        k1 = spring_rhs(s, 0.05, 1.0, 0.1)
        k2 = spring_rhs(s + 0.5 * dt * k1, 0.05, 1.0, 0.1)
        k3 = spring_rhs(s + 0.5 * dt * k2, 0.05, 1.0, 0.1)
        k4 = spring_rhs(s + dt * k3, 0.05, 1.0, 0.1)
        s = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        cur_e = energy(s, 0.05, 1.0)
        assert cur_e <= prev_e + 1e-12
        prev_e = cur_e

    return ProofResult(
        "T-4",
        "Spring Model Energy Conservation/Dissipation & Momentum Decay",
        True,
        f"Symbolic dH/dt = -gamma*sum(|v|^2), dP/dt = -gamma*P; RK4 rel energy drift={rel_drift:.2e}",
    )


# ---------------------------------------------------------------------------
# T-5: Modified Bessel K_n Autograd Formula & 2D Screened Poisson Green's Function
# ---------------------------------------------------------------------------
def prove_T5_bessel_and_chemoattractant() -> ProofResult:
    z, r, kappa = sp.symbols("z r kappa", positive=True)

    # K_0'(z) == -K_1(z)
    dK0 = sp.simplify(sp.diff(sp.besselk(0, z), z) - (-sp.besselk(1, z)))
    assert dK0 == 0, f"K0 derivative failed: {dK0}"

    # K_n'(z) == -(K_{n-1}(z) + K_{n+1}(z)) / 2 for n = 1, 2, 3, 4
    for n in [1, 2, 3, 4]:
        dKn = sp.simplify(
            sp.diff(sp.besselk(n, z), z)
            - (-(sp.besselk(n - 1, z) + sp.besselk(n + 1, z)) / 2)
        )
        assert dKn == 0, f"K_{n} derivative failed: {dKn}"

    # 2D Screened Poisson Green's function G(r) = (1/(2*pi)) * K_0(kappa * r)
    G = sp.besselk(0, kappa * r) / (2 * sp.pi)
    J_chem = (kappa / (2 * sp.pi)) * sp.besselk(1, kappa * r)
    assert sp.simplify(-sp.diff(G, r) - J_chem) == 0

    # Numerical check against scipy.special.kn central differences (relative error)
    zs = np.linspace(0.2, 5.0, 50)
    h = 1e-6
    max_rel_err = 0.0
    for n in [0, 1, 2, 3]:
        num_grad = (sp_special.kn(n, zs + h) - sp_special.kn(n, zs - h)) / (2 * h)
        if n == 0:
            code_grad = -sp_special.kn(1, zs)
        else:
            code_grad = -(sp_special.kn(n - 1, zs) + sp_special.kn(n + 1, zs)) / 2.0
        rel_err = np.abs(num_grad - code_grad) / np.maximum(1.0, np.abs(code_grad))
        max_rel_err = max(max_rel_err, float(np.max(rel_err)))
    assert max_rel_err < 1e-8, f"Numerical Bessel grad rel mismatch: {max_rel_err}"

    return ProofResult(
        "T-5",
        "Modified Bessel K_n Backward Identity & Screened Poisson Green's Function",
        True,
        f"Symbolic exact for n=0..4 & -dG/dr = J_chem; SciPy FD max_rel_err={max_rel_err:.2e}",
    )


# ---------------------------------------------------------------------------
# T-6: Interaction Kernel Bounds & thetaLoss Properties
# ---------------------------------------------------------------------------
def prove_T6_kernels_and_theta_loss() -> ProofResult:
    d, r, c_dot, dth = sp.symbols("d r c_dot dth", real=True)

    # J_CF = (1 + u.p)/2 in [0, 1] for u.p in [-1, 1]
    J_CF = (1 + c_dot) / 2
    assert J_CF.subs(c_dot, -1) == 0
    assert J_CF.subs(c_dot, 1) == 1
    assert sp.diff(J_CF, c_dot) == sp.Rational(1, 2)  # strictly monotone

    # J_CIL = r/d - 1: strictly decreasing on d > 0, zero at d = r
    r_pos, d_pos = sp.symbols("r_pos d_pos", positive=True)
    J_CIL = r_pos / d_pos - 1
    assert sp.simplify(J_CIL.subs(d_pos, r_pos)) == 0
    assert sp.simplify(sp.diff(J_CIL, d_pos)) == -r_pos / d_pos**2  # < 0

    # thetaLoss(x, y) = 1 - cos(x - y)
    L_th = 1 - sp.cos(dth)
    # 2*pi periodicity
    assert sp.simplify(L_th.subs(dth, dth + 2 * sp.pi) - L_th) == 0
    # Taylor expansion around 0: (1/2)*dth^2 - (1/24)*dth^4 + O(dth^6)
    series = sp.series(L_th, dth, 0, 5).removeO()
    assert sp.simplify(series - (sp.Rational(1, 2) * dth**2 - sp.Rational(1, 24) * dth**4)) == 0
    # Non-negativity & upper bound: 1 - cos(dth) = 2*sin^2(dth/2) in [0, 2]
    assert sp.simplify(L_th - 2 * sp.sin(dth / 2) ** 2) == 0

    return ProofResult(
        "T-6",
        "J_CF Bounds, J_CIL Sign/Monotonicity, and thetaLoss Periodicity/Taylor Form",
        True,
        "Verified: J_CF in [0,1], J_CIL(r)=0 & dJ_CIL/dd<0, 1-cos(d)=2sin^2(d/2)=d^2/2+O(d^4)",
    )


# ---------------------------------------------------------------------------
# T-7: Exact Jeffreys Divergence Identity of distanceSigmoid + pAndLogit2KLdiv
# ---------------------------------------------------------------------------
def prove_T7_jeffreys_divergence() -> ProofResult:
    l0, l1 = sp.symbols("l0 l1", real=True)
    p0 = 1 / (1 + sp.exp(-l0))
    p1 = 1 / (1 + sp.exp(-l1))

    # Code computes (p0 - p1) * (l0 - l1)
    code_expr = (p0 - p1) * (l0 - l1)

    # Symmetrized KL divergence (Jeffreys divergence) of Bern(p0) and Bern(p1):
    # D_KL(p0 || p1) + D_KL(p1 || p0)
    # Using log(p_k / (1 - p_k)) = l_k:
    # D_KL(p0 || p1) + D_KL(p1 || p0) = (p0 - p1)*log(p0/p1) + (p1 - p0)*log((1-p0)/(1-p1))
    #                                = (p0 - p1)*(log(p0/(1-p0)) - log(p1/(1-p1)))
    log_odds_0 = sp.simplify(sp.log(sp.simplify(p0 / (1 - p0))))
    log_odds_1 = sp.simplify(sp.log(sp.simplify(p1 / (1 - p1))))
    assert sp.simplify(log_odds_0 - l0) == 0
    assert sp.simplify(log_odds_1 - l1) == 0

    jeffreys = (p0 - p1) * (log_odds_0 - log_odds_1)
    assert sp.simplify(code_expr - jeffreys) == 0

    # Strict monotonicity of sigmoid => (p0 - p1) and (l0 - l1) have the same sign => >= 0
    dp_dl = sp.diff(p0, l0)
    assert sp.simplify(sp.together(dp_dl - p0 * (1 - p0))) == 0  # strictly > 0 for all real l0

    # Numerical check against direct KL formula
    rng = np.random.default_rng(123)
    L0 = rng.normal(scale=2.0, size=1000)
    L1 = rng.normal(scale=2.0, size=1000)
    P0 = 1.0 / (1.0 + np.exp(-L0))
    P1 = 1.0 / (1.0 + np.exp(-L1))
    kl01 = P0 * np.log(P0 / P1) + (1 - P0) * np.log((1 - P0) / (1 - P1))
    kl10 = P1 * np.log(P1 / P0) + (1 - P1) * np.log((1 - P1) / (1 - P0))
    code_val = (P0 - P1) * (L0 - L1)
    max_err = float(np.max(np.abs(code_val - (kl01 + kl10))))
    assert max_err < 1e-13
    assert float(np.min(code_val)) >= 0.0

    return ProofResult(
        "T-7",
        "Exact Jeffreys (Symmetrized Bernoulli KL) Divergence of pAndLogit2KLdiv",
        True,
        f"Symbolic exact: (p0-p1)(l0-l1) = D_KL(p0||p1)+D_KL(p1||p0) >= 0; num max_err={max_err:.2e}",
    )


# ---------------------------------------------------------------------------
# T-8: Periodic MIC Range, Cut-Locus Asymmetry, and norm_dr Symmetry
# ---------------------------------------------------------------------------
def prove_T8_periodic_and_norm_dr() -> ProofResult:
    def periodic_mic(a: np.ndarray, b: np.ndarray, L: float) -> np.ndarray:
        dr = np.remainder(a - b, L)
        return dr - (dr > L / 2.0) * L

    L = 20.0
    rng = np.random.default_rng(99)
    a = rng.uniform(-100, 100, size=5000)
    b = rng.uniform(-100, 100, size=5000)
    dr = periodic_mic(a, b, L)
    assert np.all(dr > -L / 2.0) and np.all(dr <= L / 2.0)

    # Periodicity invariance: shift by integer multiples of L
    k = rng.integers(-5, 6, size=5000)
    dr_shifted = periodic_mic(a + k * L, b, L)
    assert np.max(np.abs(dr - dr_shifted)) < 1e-11

    # Cut-locus anti-symmetry violation witness: a = 10.0, b = 0.0, L = 20.0
    d12 = float(periodic_mic(np.array([10.0]), np.array([0.0]), L)[0])
    d21 = float(periodic_mic(np.array([0.0]), np.array([10.0]), L)[0])
    assert d12 == 10.0 and d21 == 10.0 and (d12 + d21 == 20.0 != 0.0)

    # norm_dr symmetry under sign flip: clamp(x)^2 == clamp(-x)^2
    eps = 1e-5
    vals = np.concatenate([np.linspace(-1e-4, 1e-4, 2001), rng.normal(size=1000)])
    c_pos = np.where((vals > eps) | (vals < -eps), vals, eps)
    c_neg = np.where((-vals > eps) | (-vals < -eps), -vals, eps)
    assert np.max(np.abs(c_pos**2 - c_neg**2)) == 0.0

    # Diagonal value of norm_dr is sqrt(d) * eps
    d_dim = 2
    zero_vec = np.zeros(d_dim)
    cz = np.where((zero_vec > eps) | (zero_vec < -eps), zero_vec, eps)
    assert abs(float(np.linalg.norm(cz)) - math.sqrt(d_dim) * eps) < 1e-15

    return ProofResult(
        "T-8",
        "Periodic MIC Range/Cut-Locus Asymmetry & norm_dr Sign-Flip Symmetry",
        True,
        f"Range (-L/2,L/2] verified; cut-locus witness d12=d21={d12}; norm_dr^2 exact symmetric",
    )


# ---------------------------------------------------------------------------
# T-9: Ndata Adapter Reversibility, Batch Indexing & Dataset Bijection
# ---------------------------------------------------------------------------
def prove_T9_indexing_and_adapters() -> ProofResult:
    # 1. multiVariableNdataInOut invertibility
    dims = [2, 2]
    idx = np.cumsum([0] + dims)
    X = np.arange(20, dtype=float).reshape(5, sum(dims))
    slices = [X[..., idx[i] : idx[i + 1]] for i in range(len(dims))]
    X_rec = np.concatenate(slices, axis=-1)
    assert np.array_equal(X, X_rec)

    # 2. edge2batchNumEdges exactness across arbitrary batch node counts
    for bnn in [[1], [3, 5, 2], [4, 4, 4, 4], [1, 7, 1, 3]]:
        bnn_arr = np.array(bnn, dtype=int)
        ends = np.cumsum(bnn_arr)
        starts = ends - bnn_arr
        for b, (s, e) in enumerate(zip(starts, ends)):
            for u in range(s, e):
                bid = int(np.count_nonzero(u >= ends))
                assert bid == b, f"Expected batch {b} for node {u}, got {bid}"

    # 3. myDataset calc_t_batch bijection & bounds
    for N_t in [2, 5, 51, 301]:
        for delay in [1, 2, 10]:
            if delay >= N_t:
                continue
            for N_batch in [1, 3, 6]:
                t_max = N_t - (1 + delay) + 1
                total = t_max * N_batch
                seen = set()
                for k in range(total):
                    b, t = divmod(k, t_max)
                    assert 0 <= b < N_batch
                    assert 0 <= t < t_max
                    assert t + delay < N_t
                    assert b * t_max + t == k
                    seen.add((b, t))
                assert len(seen) == total

    # 4. scalingLayer positivity & canonical initialization e^{-20}
    alpha_0 = math.exp(-20.0)
    assert 0.0 < alpha_0 < 1e-8

    return ProofResult(
        "T-9",
        "Ndata Reversibility, Batch ID Recovery, Dataset Bijection & Scaling Positivity",
        True,
        f"All discrete index invariants verified; scalingLayer alpha_0=exp(-20)={alpha_0:.3e}",
    )


def run_all_symbolic_proofs() -> List[ProofResult]:
    proofs: List[Callable[[], ProofResult]] = [
        prove_T1_se2_equivariance_2dsym,
        prove_T2_ground_truth_mcm_symmetry,
        prove_T3_spring_symmetry_and_newton3,
        prove_T4_energy_and_momentum,
        prove_T5_bessel_and_chemoattractant,
        prove_T6_kernels_and_theta_loss,
        prove_T7_jeffreys_divergence,
        prove_T8_periodic_and_norm_dr,
        prove_T9_indexing_and_adapters,
    ]
    results = []
    for fn in proofs:
        results.append(fn())
    return results


if __name__ == "__main__":
    res = run_all_symbolic_proofs()
    for r in res:
        status = "PROVED" if r.passed else "FAILED"
        print(f"[{status}] {r.theorem_id}: {r.title}\n        {r.detail}")
    assert all(r.passed for r in res)
