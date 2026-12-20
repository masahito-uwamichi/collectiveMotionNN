"""
Exhaustive explicit-state model checker mirroring the TLA+ specifications:
  1. formal/tla/EdgeRefreshProtocol.tla  (both SPEC and IMPL audit modes)
  2. formal/tla/TrainingPipeline.tla     (SPEC verification)

Explores 100% of the reachable finite state space via BFS, checks every safety
invariant at every reachable state, and extracts minimal-length counterexample
traces for each implementation defect (A-04, A-05, A-06, A-10, A-16) in IMPL mode.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, NamedTuple, Optional, Set, Tuple


# ============================================================================
# Model 1: EdgeRefreshProtocol (mirrors formal/tla/EdgeRefreshProtocol.tla)
# ============================================================================

class EdgeRefreshState(NamedTuple):
    phase: str                  # "UNINIT" | "READY" | "DELETED"
    wrapper_state: int          # 0 | 1 | 2
    wrapper_edges_valid: bool
    cached_state: int           # 0 | 1 | 2
    cached_edges_valid: bool
    force_update: bool
    return_score: bool
    cond_return_score: bool
    n_multi_batch: int          # 1 | 2
    cond_multi_batch: bool
    score_calc_multi_batch: bool
    score: str                  # "NONE" | "VALID" | "CORRUPTED_ARGS"
    processed_score_len: int
    last_score_time: int
    last_solver_time: int
    sticky_force_bug: bool


@dataclass
class ModelCheckSummary:
    model_name: str
    mode: str
    states_explored: int
    transitions_explored: int
    invariants_checked: List[str]
    violations: Dict[str, List[Tuple[str, object]]]


def er_init_states(audit_mode: str, batch_sizes=(1, 2)) -> List[EdgeRefreshState]:
    inits = []
    for mb in batch_sizes:
        for rs in (False, True):
            for fu in (False, True):
                inits.append(
                    EdgeRefreshState(
                        phase="UNINIT",
                        wrapper_state=0,
                        wrapper_edges_valid=False,
                        cached_state=0,
                        cached_edges_valid=False,
                        force_update=fu,
                        return_score=rs,
                        cond_return_score=rs,
                        n_multi_batch=1 if audit_mode == "IMPL" else mb,
                        cond_multi_batch=(mb > 1),
                        score_calc_multi_batch=(mb > 1),
                        score="NONE",
                        processed_score_len=0,
                        last_score_time=0,
                        last_solver_time=0,
                        sticky_force_bug=False,
                    )
                )
    return inits


def er_next_states(
    s: EdgeRefreshState,
    audit_mode: str,
    max_time: int = 3,
    state_space=(1, 2),
    batch_sizes=(1, 2),
) -> List[Tuple[str, EdgeRefreshState]]:
    out: List[Tuple[str, EdgeRefreshState]] = []

    # Action 1: LoadGraph(x, hasArgs)
    for x in state_space:
        for has_args in (False, True):
            new_score = (
                "CORRUPTED_ARGS"
                if (audit_mode == "IMPL" and has_args)
                else ("VALID" if s.return_score else "NONE")
            )
            ns = s._replace(
                phase="READY",
                wrapper_state=x,
                wrapper_edges_valid=True,
                cached_state=x,
                cached_edges_valid=False if audit_mode == "IMPL" else True,
                score=new_score,
                processed_score_len=0,
                last_score_time=0,
                last_solver_time=0,
            )
            out.append((f"LoadGraph(x={x}, hasArgs={has_args})", ns))

    # Action 2: SolverEval(t, x)
    if s.phase == "READY":
        for t in range(s.last_solver_time, max_time + 1):
            for x in state_space:
                skip = (not s.force_update) and (s.cached_state == x)
                if skip:
                    ns = s._replace(
                        wrapper_edges_valid=(s.wrapper_state == x and s.wrapper_edges_valid),
                        last_solver_time=t,
                    )
                else:
                    if s.return_score and t > s.last_score_time:
                        new_len = (
                            s.processed_score_len + 1
                            if s.processed_score_len < max_time
                            else s.processed_score_len
                        )
                        ns = s._replace(
                            wrapper_state=x,
                            wrapper_edges_valid=True,
                            cached_state=x,
                            cached_edges_valid=True,
                            score="VALID",
                            processed_score_len=new_len,
                            last_score_time=t,
                            last_solver_time=t,
                        )
                    else:
                        ns = s._replace(
                            wrapper_state=x,
                            wrapper_edges_valid=True,
                            cached_state=x,
                            cached_edges_valid=True,
                            last_solver_time=t,
                        )
                out.append((f"SolverEval(t={t}, x={x})", ns))

    # Action 3a: ResetMultiBatch(newMb)
    for mb in batch_sizes:
        ns = s._replace(
            n_multi_batch=mb,
            cond_multi_batch=(mb > 1),
            score_calc_multi_batch=(
                s.score_calc_multi_batch if audit_mode == "IMPL" else (mb > 1)
            ),
        )
        out.append((f"ResetMultiBatch(mb={mb})", ns))

    # Action 3b: ResetReturnScore(newRs)
    for rs in (False, True):
        ns = s._replace(return_score=rs, cond_return_score=rs)
        out.append((f"ResetReturnScore(rs={rs})", ns))

    # Action 3c: ScoreFallbackForceUpdate
    if (
        s.phase == "READY"
        and s.return_score
        and s.processed_score_len == 0
        and not s.force_update
    ):
        ns = s._replace(
            force_update=True if audit_mode == "IMPL" else False,
            sticky_force_bug=True if audit_mode == "IMPL" else False,
            wrapper_edges_valid=True,
            cached_edges_valid=True,
            score="VALID",
            processed_score_len=1,
            last_score_time=max(s.last_solver_time, s.last_score_time),
        )
        out.append(("ScoreFallbackForceUpdate", ns))

    # Action 4: DeleteGraph
    if s.phase == "READY":
        ns = s._replace(
            phase="DELETED",
            wrapper_state=0,
            wrapper_edges_valid=False,
            cached_state=0,
            cached_edges_valid=False,
            score="NONE",
            processed_score_len=0,
            last_score_time=0,
            last_solver_time=0,
        )
        out.append(("DeleteGraph", ns))

    return out


def er_invariants(s: EdgeRefreshState) -> Dict[str, bool]:
    return {
        "Inv_WrapperEdgesFresh": (s.phase != "READY") or s.wrapper_edges_valid,
        "Inv_CachedEdgesFresh": (s.phase != "READY") or s.cached_edges_valid,
        "Inv_ScoreNeverCorrupted": s.score != "CORRUPTED_ARGS",
        "Inv_MultiBatchConsistency": (
            ((s.n_multi_batch > 1) == s.cond_multi_batch)
            and (s.cond_multi_batch == s.score_calc_multi_batch)
        ),
        "Inv_ReturnScoreConsistency": s.return_score == s.cond_return_score,
        "Inv_ScoreMonotonicity": (
            s.last_score_time <= s.last_solver_time
            and s.processed_score_len <= s.last_score_time + 1
        ),
        "Inv_NoStickyForceUpdate": not s.sticky_force_bug,
        "Inv_CleanAfterDelete": (s.phase != "DELETED")
        or (
            s.wrapper_state == 0
            and s.cached_state == 0
            and s.score == "NONE"
            and s.processed_score_len == 0
            and s.last_score_time == 0
        ),
    }


def check_edge_refresh_protocol(audit_mode: str, max_time: int = 3) -> ModelCheckSummary:
    inits = er_init_states(audit_mode)
    visited: Set[EdgeRefreshState] = set()
    parent: Dict[EdgeRefreshState, Tuple[Optional[EdgeRefreshState], str]] = {}
    q: deque[EdgeRefreshState] = deque()

    for st in inits:
        if st not in visited:
            visited.add(st)
            parent[st] = (None, "Init")
            q.append(st)

    violations: Dict[str, List[Tuple[str, object]]] = {}
    transitions = 0
    inv_names = list(er_invariants(inits[0]).keys())

    def reconstruct(st: EdgeRefreshState) -> List[Tuple[str, object]]:
        trace: List[Tuple[str, object]] = []
        cur: Optional[EdgeRefreshState] = st
        while cur is not None:
            prev, act = parent[cur]
            trace.append((act, cur))
            cur = prev
        trace.reverse()
        return trace

    while q:
        s = q.popleft()
        inv_res = er_invariants(s)
        for name, ok in inv_res.items():
            if not ok and name not in violations:
                violations[name] = reconstruct(s)

        for act, ns in er_next_states(s, audit_mode, max_time=max_time):
            transitions += 1
            if ns not in visited:
                visited.add(ns)
                parent[ns] = (s, act)
                q.append(ns)

    return ModelCheckSummary(
        model_name="EdgeRefreshProtocol.tla",
        mode=audit_mode,
        states_explored=len(visited),
        transitions_explored=transitions,
        invariants_checked=inv_names,
        violations=violations,
    )


# ============================================================================
# Model 2: TrainingPipeline (mirrors formal/tla/TrainingPipeline.tla)
# ============================================================================

class TrainingState(NamedTuple):
    stage: str
    train_batches: Tuple[int, ...]
    valid_batches: Tuple[int, ...]
    test_batches: Tuple[int, ...]
    epoch: int
    i_minibatch: int
    flg_zero_grad: bool
    unflushed_grads: int
    total_backwards: int
    total_steps: int
    scheduler_steps: int
    current_valid_loss: int
    best_valid_loss: int
    checkpoint_saved: bool
    checkpoint_graph_cleared: bool
    model_has_graph: bool


INF_LOSS = 999


def check_training_pipeline(
    n_batch: int = 4,
    n_valid: int = 2,
    n_test: int = 0,
    num_minibatches: int = 5,
    accum_steps: int = 2,
    max_epochs: int = 2,
    loss_domain=(1, 2, 3),
) -> ModelCheckSummary:
    init = TrainingState(
        stage="SIMULATE",
        train_batches=(),
        valid_batches=(),
        test_batches=(),
        epoch=0,
        i_minibatch=0,
        flg_zero_grad=True,
        unflushed_grads=0,
        total_backwards=0,
        total_steps=0,
        scheduler_steps=0,
        current_valid_loss=0,
        best_valid_loss=INF_LOSS,
        checkpoint_saved=False,
        checkpoint_graph_cleared=True,
        model_has_graph=False,
    )

    all_batches = set(range(1, n_batch + 1))

    def invariants(s: TrainingState) -> Dict[str, bool]:
        tr, va, te = set(s.train_batches), set(s.valid_batches), set(s.test_batches)
        return {
            "Inv_NoDataLeakage": (s.stage in ("SIMULATE", "SPLIT"))
            or (
                len(tr & va) == 0
                and len(tr & te) == 0
                and len(va & te) == 0
                and (tr | va | te) == all_batches
            ),
            "Inv_NoLostGradients": (s.stage not in ("VALIDATE", "CHECKPOINT", "DONE"))
            or (s.unflushed_grads == 0),
            "Inv_AccumBounds": s.unflushed_grads <= accum_steps,
            "Inv_CheckpointSavedAfterFirstEpoch": (s.epoch < 1)
            or (s.checkpoint_saved and s.best_valid_loss in loss_domain),
            "Inv_CheckpointGraphClean": (not s.checkpoint_saved)
            or s.checkpoint_graph_cleared,
            "Inv_SchedulerExact": (
                ((s.stage not in ("VALIDATE", "CHECKPOINT")) or s.scheduler_steps == s.epoch + 1)
                and ((s.stage != "DONE") or s.scheduler_steps == max_epochs)
            ),
        }

    def next_states(s: TrainingState) -> List[Tuple[str, TrainingState]]:
        out: List[Tuple[str, TrainingState]] = []
        if s.stage == "SIMULATE":
            out.append(("FinishSimulate", s._replace(stage="SPLIT", model_has_graph=False)))
        elif s.stage == "SPLIT":
            for va in combinations(range(1, n_batch + 1), n_valid):
                rem = sorted(all_batches - set(va))
                for te in combinations(rem, n_test):
                    tr = tuple(sorted(set(rem) - set(te)))
                    out.append(
                        (
                            f"SplitDataset(tr={tr},va={va},te={te})",
                            s._replace(
                                stage="TRAIN_EPOCH",
                                train_batches=tr,
                                valid_batches=va,
                                test_batches=te,
                                epoch=0,
                                i_minibatch=0,
                                flg_zero_grad=True,
                                unflushed_grads=0,
                            ),
                        )
                    )
        elif s.stage == "TRAIN_EPOCH" and s.i_minibatch < num_minibatches:
            nxt = s.i_minibatch + 1
            grads = (0 if s.flg_zero_grad else s.unflushed_grads) + 1
            do_step = (nxt % accum_steps) == 0
            out.append(
                (
                    f"TrainMinibatch(i={nxt})",
                    s._replace(
                        i_minibatch=nxt,
                        total_backwards=s.total_backwards + 1,
                        model_has_graph=True,
                        total_steps=s.total_steps + (1 if do_step else 0),
                        unflushed_grads=0 if do_step else grads,
                        flg_zero_grad=True if do_step else False,
                        stage="TRAIN_FLUSH" if nxt == num_minibatches else "TRAIN_EPOCH",
                    ),
                )
            )
        elif s.stage == "TRAIN_FLUSH":
            has_tail = (s.i_minibatch % accum_steps) > 0
            out.append(
                (
                    "FlushAndSchedule",
                    s._replace(
                        total_steps=s.total_steps + (1 if has_tail else 0),
                        unflushed_grads=0 if has_tail else s.unflushed_grads,
                        scheduler_steps=s.scheduler_steps + 1,
                        stage="VALIDATE",
                    ),
                )
            )
        elif s.stage == "VALIDATE":
            for vl in loss_domain:
                out.append(
                    (
                        f"RunValidation(loss={vl})",
                        s._replace(
                            current_valid_loss=vl,
                            model_has_graph=True,
                            stage="CHECKPOINT",
                        ),
                    )
                )
        elif s.stage == "CHECKPOINT":
            improved = s.current_valid_loss < s.best_valid_loss
            next_ep = s.epoch + 1
            done = next_ep >= max_epochs
            out.append(
                (
                    f"MaybeCheckpoint(improved={improved})",
                    s._replace(
                        best_valid_loss=s.current_valid_loss if improved else s.best_valid_loss,
                        checkpoint_saved=True if improved else s.checkpoint_saved,
                        model_has_graph=False if improved else s.model_has_graph,
                        checkpoint_graph_cleared=True if improved else s.checkpoint_graph_cleared,
                        epoch=next_ep,
                        i_minibatch=s.i_minibatch if done else 0,
                        flg_zero_grad=s.flg_zero_grad if done else True,
                        stage="DONE" if done else "TRAIN_EPOCH",
                    ),
                )
            )
        return out

    visited: Set[TrainingState] = {init}
    parent: Dict[TrainingState, Tuple[Optional[TrainingState], str]] = {init: (None, "Init")}
    q: deque[TrainingState] = deque([init])
    violations: Dict[str, List[Tuple[str, object]]] = {}
    transitions = 0
    inv_names = list(invariants(init).keys())

    while q:
        s = q.popleft()
        for name, ok in invariants(s).items():
            if not ok and name not in violations:
                trace = []
                cur: Optional[TrainingState] = s
                while cur is not None:
                    prev, act = parent[cur]
                    trace.append((act, cur))
                    cur = prev
                trace.reverse()
                violations[name] = trace

        for act, ns in next_states(s):
            transitions += 1
            if ns not in visited:
                visited.add(ns)
                parent[ns] = (s, act)
                q.append(ns)

    return ModelCheckSummary(
        model_name="TrainingPipeline.tla",
        mode="SPEC",
        states_explored=len(visited),
        transitions_explored=transitions,
        invariants_checked=inv_names,
        violations=violations,
    )


def run_all_model_checks() -> List[ModelCheckSummary]:
    return [
        check_edge_refresh_protocol("SPEC", max_time=3),
        check_edge_refresh_protocol("IMPL", max_time=2),
        check_training_pipeline(),
    ]


if __name__ == "__main__":
    for summary in run_all_model_checks():
        print(
            f"=== {summary.model_name} [mode={summary.mode}] ===\n"
            f"  Reachable states: {summary.states_explored}, transitions: {summary.transitions_explored}\n"
            f"  Invariants checked ({len(summary.invariants_checked)}): {', '.join(summary.invariants_checked)}"
        )
        if not summary.violations:
            print("  Result: ALL INVARIANTS HELD (0 violations)")
        else:
            print(f"  Result: {len(summary.violations)} INVARIANT VIOLATIONS WITNESSED (expected in IMPL audit):")
            for inv_name, trace in summary.violations.items():
                steps = " -> ".join(act for act, _ in trace)
                print(f"    * {inv_name} (len={len(trace)-1}): {steps}")
