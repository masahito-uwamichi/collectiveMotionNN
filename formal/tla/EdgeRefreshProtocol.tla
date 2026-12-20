------------------------- MODULE EdgeRefreshProtocol -------------------------
(***************************************************************************)
(* Formal TLA+ specification of the dynamic graph edge-refresh protocol    *)
(* implemented across:                                                     *)
(*   - collectiveMotionNN/graph_utils.py     (edgeRefresh, update_edges)   *)
(*   - collectiveMotionNN/wrapper_modules.py (dynamicGNDEmodule, wrappers) *)
(*   - collectiveMotionNN/sample_modules.py  (radiusgraphEdge,             *)
(*                                            distanceSigmoid)             *)
(*                                                                         *)
(* AuditMode = "SPEC" models the corrected ideal specification.            *)
(* AuditMode = "IMPL" faithfully models the actual repository bugs         *)
(* (A-04, A-05, A-06, A-10, A-16) so TLC produces minimal counterexamples. *)
(***************************************************************************)

EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    MaxTime,        \* Upper bound on discrete solver evaluation time (e.g., 3)
    StateSpace,     \* Abstract finite set of particle configurations (e.g., {1, 2})
    BatchSizes,     \* Set of admissible N_multiBatch values (e.g., {1, 2})
    AuditMode       \* "SPEC" or "IMPL"

ASSUME MaxTime \in Nat /\ MaxTime >= 1
ASSUME StateSpace # {}
ASSUME BatchSizes \subseteq (Nat \ {0})
ASSUME AuditMode \in {"SPEC", "IMPL"}

VARIABLES
    \* Lifecycle phase of dynamicGODEwrapper / dynamicGSDEwrapper
    phase,                   \* "UNINIT" | "READY" | "DELETED"

    \* Graph state held by wrapper vs cached inside edgeRefresh
    wrapperState,            \* Abstract particle state x in wrapper.graph
    wrapperEdgesValid,       \* TRUE iff wrapper.graph edges match wrapperState
    cachedState,             \* Abstract particle state x in edgeRefresh.graph
    cachedEdgesValid,        \* TRUE iff edgeRefresh.graph edges match cachedState

    \* Mode flags across edgeRefresh, edgeConditionModule, scoreCalcModule
    forceUpdate,             \* BOOLEAN: edgeRefresh.forceUpdate
    returnScore,             \* BOOLEAN: edgeRefresh.returnScore
    condReturnScore,         \* BOOLEAN: edgeConditionModule.returnScore
    nMultiBatch,             \* Nat: edgeRefresh.N_multiBatch
    condMultiBatch,          \* BOOLEAN: edgeConditionModule.multiBatch
    scoreCalcMultiBatch,     \* BOOLEAN: scoreCalcModule.multiBatch

    \* Score tracking state in edgeRefresh
    score,                   \* "NONE" | "VALID" | "CORRUPTED_ARGS"
    processedScoreLen,       \* Nat: Len(edgeRefresh.processedScore)
    lastScoreTime,           \* Nat: edgeRefresh.lastScoreCalculationTime

    \* History variable recording whether a step occurred at strictly greater t
    lastSolverTime,          \* Nat
    stickyForceBugTriggered  \* BOOLEAN (tracks A-16 sticky forceUpdate)

vars == << phase, wrapperState, wrapperEdgesValid, cachedState, cachedEdgesValid,
           forceUpdate, returnScore, condReturnScore, nMultiBatch,
           condMultiBatch, scoreCalcMultiBatch, score, processedScoreLen,
           lastScoreTime, lastSolverTime, stickyForceBugTriggered >>

-----------------------------------------------------------------------------
(* Type Invariant *)

TypeOK ==
    /\ phase \in {"UNINIT", "READY", "DELETED"}
    /\ wrapperState \in StateSpace \cup {0}
    /\ wrapperEdgesValid \in BOOLEAN
    /\ cachedState \in StateSpace \cup {0}
    /\ cachedEdgesValid \in BOOLEAN
    /\ forceUpdate \in BOOLEAN
    /\ returnScore \in BOOLEAN
    /\ condReturnScore \in BOOLEAN
    /\ nMultiBatch \in BatchSizes
    /\ condMultiBatch \in BOOLEAN
    /\ scoreCalcMultiBatch \in BOOLEAN
    /\ score \in {"NONE", "VALID", "CORRUPTED_ARGS"}
    /\ processedScoreLen \in 0..MaxTime
    /\ lastScoreTime \in 0..MaxTime
    /\ lastSolverTime \in 0..MaxTime
    /\ stickyForceBugTriggered \in BOOLEAN

-----------------------------------------------------------------------------
(* Initial State: right after constructing edgeConditionModule + edgeRefresh *)

Init ==
    \E mb \in BatchSizes, rs \in BOOLEAN, fu \in BOOLEAN :
        /\ phase = "UNINIT"
        /\ wrapperState = 0
        /\ wrapperEdgesValid = FALSE
        /\ cachedState = 0
        /\ cachedEdgesValid = FALSE
        /\ forceUpdate = fu
        /\ returnScore = rs
        /\ condReturnScore = rs
        /\ nMultiBatch = IF AuditMode = "IMPL" THEN 1 ELSE mb
           \* In IMPL (A-10): init_SDEwrappers hardcodes N_batch_edgeUpdate=1
           \* while edgeModule was created with multiBatch = (mb > 1)
        /\ condMultiBatch = (mb > 1)
        /\ scoreCalcMultiBatch = (mb > 1)
        /\ score = "NONE"
        /\ processedScoreLen = 0
        /\ lastScoreTime = 0
        /\ lastSolverTime = 0
        /\ stickyForceBugTriggered = FALSE

-----------------------------------------------------------------------------
(* Action 1: wrapper.loadGraph(g, args) -> edgeInitialize -> createEdge *)

LoadGraph(x, hasArgs) ==
    /\ phase \in {"UNINIT", "READY", "DELETED"}
    /\ x \in StateSpace
    /\ hasArgs \in BOOLEAN
    /\ phase' = "READY"
    /\ wrapperState' = x
    /\ wrapperEdgesValid' = TRUE
    /\ cachedState' = x
    /\ cachedEdgesValid' = IF AuditMode = "IMPL" THEN FALSE ELSE TRUE
       \* A-04: edgeRefresh.createEdge calls self.loadGraph(gr) BEFORE
       \* update_adjacency(gr) returns the newly batched graph out[0].
    /\ score' =
        IF AuditMode = "IMPL" /\ hasArgs
        THEN "CORRUPTED_ARGS"
             \* A-05: dynamicGNDEmodule.edgeInitialize calls createEdge(gr, args)
             \* binding `args` to the positional parameter `score`!
        ELSE IF returnScore THEN "VALID" ELSE "NONE"
    /\ processedScoreLen' = 0
    /\ lastScoreTime' = 0
    /\ lastSolverTime' = 0
    /\ UNCHANGED << forceUpdate, returnScore, condReturnScore, nMultiBatch,
                    condMultiBatch, scoreCalcMultiBatch, stickyForceBugTriggered >>

-----------------------------------------------------------------------------
(* Action 2: Solver calls wrapper.forward(t, x) / wrapper.f(t, x) *)

SolverEval(t, x) ==
    /\ phase = "READY"
    /\ t \in 0..MaxTime
    /\ t >= lastSolverTime
    /\ x \in StateSpace
    /\ LET skip == (~forceUpdate) /\ (cachedState = x)
       IN
       IF skip THEN
           \* judge_skipUpdate returned TRUE: reuse graph without rebuilding
           /\ wrapperState' = wrapperState
           /\ wrapperEdgesValid' = (wrapperState = x /\ wrapperEdgesValid)
           /\ cachedState' = cachedState
           /\ cachedEdgesValid' = cachedEdgesValid
           /\ score' = score
           /\ processedScoreLen' = processedScoreLen
           /\ lastScoreTime' = lastScoreTime
       ELSE
           \* forward_forceUpdate executes edge rebuild + postProcess
           /\ wrapperState' = x
           /\ wrapperEdgesValid' = TRUE
           /\ cachedState' = x
           /\ cachedEdgesValid' = TRUE
           /\ IF returnScore /\ (t > lastScoreTime) THEN
                  /\ score' = "VALID"
                  /\ processedScoreLen' =
                        IF processedScoreLen < MaxTime
                        THEN processedScoreLen + 1
                        ELSE processedScoreLen
                  /\ lastScoreTime' = t
              ELSE
                  /\ score' = score
                  /\ processedScoreLen' = processedScoreLen
                  /\ lastScoreTime' = lastScoreTime
    /\ lastSolverTime' = t
    /\ UNCHANGED << phase, forceUpdate, returnScore, condReturnScore,
                    nMultiBatch, condMultiBatch, scoreCalcMultiBatch,
                    stickyForceBugTriggered >>

-----------------------------------------------------------------------------
(* Action 3: Runtime mode reconfiguration *)

ResetMultiBatch(newMb) ==
    /\ newMb \in BatchSizes
    /\ nMultiBatch' = newMb
    /\ condMultiBatch' = (newMb > 1)
    /\ scoreCalcMultiBatch' =
        IF AuditMode = "IMPL"
        THEN scoreCalcMultiBatch
             \* A-06: radiusgraphEdge.set_multiBatch fails to update
             \* self.scoreCalcModule.def_selfloop_batch(multiBatch=...)
        ELSE (newMb > 1)
    /\ UNCHANGED << phase, wrapperState, wrapperEdgesValid, cachedState,
                    cachedEdgesValid, forceUpdate, returnScore, condReturnScore,
                    score, processedScoreLen, lastScoreTime, lastSolverTime,
                    stickyForceBugTriggered >>

ResetReturnScore(newRs) ==
    /\ newRs \in BOOLEAN
    /\ returnScore' = newRs
    /\ condReturnScore' = newRs
    /\ UNCHANGED << phase, wrapperState, wrapperEdgesValid, cachedState,
                    cachedEdgesValid, forceUpdate, nMultiBatch, condMultiBatch,
                    scoreCalcMultiBatch, score, processedScoreLen,
                    lastScoreTime, lastSolverTime, stickyForceBugTriggered >>

\* Models fallback in training loop when useScore=True and len(score())==0 (A-16)
ScoreFallbackForceUpdate ==
    /\ phase = "READY"
    /\ returnScore = TRUE
    /\ processedScoreLen = 0
    /\ forceUpdate = FALSE
    /\ IF AuditMode = "IMPL" THEN
           /\ forceUpdate' = TRUE
           /\ stickyForceBugTriggered' = TRUE
       ELSE
           /\ forceUpdate' = FALSE
           /\ stickyForceBugTriggered' = FALSE
    /\ wrapperEdgesValid' = TRUE
    /\ cachedEdgesValid' = TRUE
    /\ score' = "VALID"
    /\ processedScoreLen' = 1
    /\ lastScoreTime' = IF lastSolverTime > lastScoreTime THEN lastSolverTime ELSE lastScoreTime
    /\ UNCHANGED << phase, wrapperState, cachedState, returnScore,
                    condReturnScore, nMultiBatch, condMultiBatch,
                    scoreCalcMultiBatch, lastSolverTime >>

-----------------------------------------------------------------------------
(* Action 4: wrapper.deleteGraph() before serialization / checkpointing *)

DeleteGraph ==
    /\ phase = "READY"
    /\ phase' = "DELETED"
    /\ wrapperState' = 0
    /\ wrapperEdgesValid' = FALSE
    /\ cachedState' = 0
    /\ cachedEdgesValid' = FALSE
    /\ score' = "NONE"
    /\ processedScoreLen' = 0
    /\ lastScoreTime' = 0
    /\ lastSolverTime' = 0
    /\ UNCHANGED << forceUpdate, returnScore, condReturnScore, nMultiBatch,
                    condMultiBatch, scoreCalcMultiBatch, stickyForceBugTriggered >>

-----------------------------------------------------------------------------
(* Next-State Relation and Specification *)

Next ==
    \/ \E x \in StateSpace, a \in BOOLEAN : LoadGraph(x, a)
    \/ \E t \in 0..MaxTime, x \in StateSpace : SolverEval(t, x)
    \/ \E mb \in BatchSizes : ResetMultiBatch(mb)
    \/ \E rs \in BOOLEAN : ResetReturnScore(rs)
    \/ ScoreFallbackForceUpdate
    \/ DeleteGraph

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Safety Invariants *)

\* Inv1: After LoadGraph or SolverEval, wrapper graph edges must match its state
Inv_WrapperEdgesFresh ==
    (phase = "READY") => wrapperEdgesValid

\* Inv2: Cached graph inside edgeRefresh must also hold valid edges (catches A-04)
Inv_CachedEdgesFresh ==
    (phase = "READY") => cachedEdgesValid

\* Inv3: Positional argument `args` must never corrupt `score` (catches A-05)
Inv_ScoreNeverCorrupted ==
    score # "CORRUPTED_ARGS"

\* Inv4: Multi-batch flags across edgeRefresh, edgeConditionModule, scoreCalcModule
\*       must remain mutually consistent (catches A-06 and A-10)
Inv_MultiBatchConsistency ==
    /\ (nMultiBatch > 1) <=> condMultiBatch
    /\ condMultiBatch <=> scoreCalcMultiBatch

\* Inv5: returnScore flag must stay synchronized across edgeRefresh & edgeConditionModule
Inv_ReturnScoreConsistency ==
    returnScore <=> condReturnScore

\* Inv6: Score timestamp never exceeds last solver evaluation time and
\*       processedScoreLen <= lastScoreTime (at most one append per strictly increasing t)
Inv_ScoreMonotonicity ==
    /\ lastScoreTime <= lastSolverTime
    /\ processedScoreLen <= lastScoreTime + 1

\* Inv7: Fallback score evaluation must not leave forceUpdate permanently sticky (catches A-16)
Inv_NoStickyForceUpdate ==
    ~stickyForceBugTriggered

\* Inv8: After deleteGraph, all graph and score references are cleared
Inv_CleanAfterDelete ==
    (phase = "DELETED") =>
        /\ wrapperState = 0
        /\ cachedState = 0
        /\ score = "NONE"
        /\ processedScoreLen = 0
        /\ lastScoreTime = 0

SafetySpec ==
    /\ TypeOK
    /\ Inv_WrapperEdgesFresh
    /\ Inv_CachedEdgesFresh
    /\ Inv_ScoreNeverCorrupted
    /\ Inv_MultiBatchConsistency
    /\ Inv_ReturnScoreConsistency
    /\ Inv_ScoreMonotonicity
    /\ Inv_NoStickyForceUpdate
    /\ Inv_CleanAfterDelete

=============================================================================
