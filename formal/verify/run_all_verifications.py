"""
Unified formal verification runner for collectiveMotionNN.

Executes:
  1. SymPy symbolic theorem proofs & numerical cross-checks (T-1 .. T-9)
  2. Exhaustive explicit-state model checking of TLA+ specifications
     (EdgeRefreshProtocol SPEC + IMPL audit, TrainingPipeline SPEC)
  3. Bounded relational checking of Alloy assertions (A1 .. A6)
  4. Static AST & notebook JSON audit of all 16 identified defects (A-01 .. A-16)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from verify_relational_and_ast import run_all_relational_and_ast
from verify_state_machines import run_all_model_checks
from verify_symbolic_proofs import run_all_symbolic_proofs


def main() -> int:
    print("=" * 78)
    print("collectiveMotionNN Formal Verification Suite")
    print("=" * 78)

    # 1. Symbolic Proofs
    print("\n[1/4] Symbolic & Analytical Theorem Proofs (SymPy + SciPy/NumPy)")
    proofs = run_all_symbolic_proofs()
    for p in proofs:
        tag = "PROVED" if p.passed else "FAILED"
        print(f"  [{tag}] {p.theorem_id}: {p.title}")
        print(f"           -> {p.detail}")
    assert all(p.passed for p in proofs), "One or more symbolic proofs failed"

    # 2. Explicit-State Model Checking (TLA+ mirror)
    print("\n[2/4] Exhaustive State-Space Model Checking (TLA+ Specs)")
    mc_results = run_all_model_checks()
    for mc in mc_results:
        print(
            f"  [{mc.model_name} | mode={mc.mode}] "
            f"states={mc.states_explored}, transitions={mc.transitions_explored}"
        )
        if mc.mode == "SPEC":
            assert len(mc.violations) == 0, f"SPEC violation in {mc.model_name}: {mc.violations.keys()}"
            print(f"           -> ALL {len(mc.invariants_checked)} INVARIANTS VERIFIED (0 violations)")
        else:
            expected_impl_violations = {
                "Inv_CachedEdgesFresh",
                "Inv_ScoreNeverCorrupted",
                "Inv_MultiBatchConsistency",
                "Inv_NoStickyForceUpdate",
            }
            found = set(mc.violations.keys())
            assert expected_impl_violations.issubset(found), (
                f"Expected IMPL violations {expected_impl_violations}, got {found}"
            )
            print(f"           -> WITNESSED {len(found)} EXPECTED IMPL DEFECT VIOLATIONS:")
            for inv_name in sorted(found):
                trace = mc.violations[inv_name]
                steps = " -> ".join(act for act, _ in trace)
                print(f"              * {inv_name} (depth={len(trace)-1}): {steps}")

    # 3 & 4. Bounded Relational (Alloy mirror) + Static AST Audit
    rel_results, ast_results = run_all_relational_and_ast()
    print("\n[3/4] Bounded Relational Verification (Alloy Assertions A1..A6)")
    for item in rel_results:
        tag = "VERIFIED" if item.passed else "FAILED"
        print(f"  [{tag}] {item.check_id}: {item.description}")
        print(f"             -> {item.evidence}")
    assert all(item.passed for item in rel_results)

    print("\n[4/4] Static AST & Notebook Audit of Implementation Defects (A-01..A-16)")
    for item in ast_results:
        tag = "CONFIRMED" if item.passed else "NOT FOUND"
        print(f"  [{tag}] {item.check_id}: {item.description} [{item.evidence}]")
    assert all(item.passed for item in ast_results)

    print("\n" + "=" * 78)
    print(
        f"SUMMARY: {len(proofs)}/9 theorems proved | "
        f"{sum(m.states_explored for m in mc_results)} states model-checked | "
        f"{len(rel_results)}/2 Alloy assertion suites verified | "
        f"{len(ast_results)}/16 AST defects confirmed"
    )
    print("ALL VERIFICATION CHECKS PASSED.")
    print("=" * 78)

    if "--json" in sys.argv:
        out_path = Path(__file__).parent / "verification_summary.json"
        payload = {
            "theorems": [p.__dict__ for p in proofs],
            "model_checks": [
                {
                    "model_name": m.model_name,
                    "mode": m.mode,
                    "states_explored": m.states_explored,
                    "transitions_explored": m.transitions_explored,
                    "invariants_checked": m.invariants_checked,
                    "violations": {
                        k: [act for act, _ in v] for k, v in m.violations.items()
                    },
                }
                for m in mc_results
            ],
            "relational": [r.__dict__ for r in rel_results],
            "ast_audit": [a.__dict__ for a in ast_results],
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote JSON report to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
