--------------------------- MODULE TrainingPipeline ---------------------------
(***************************************************************************)
(* Formal TLA+ specification of the Simulation -> Split -> Training ->     *)
(* Validation -> Checkpointing pipeline implemented in:                    *)
(*   - springPotentialModel_nonParametric2DFullODELearn_optimizers.py      *)
(*   - multitypedCollectiveMotion_nonParametricODE2Dsym_clarified.py       *)
(*                                                                         *)
(* Verifies:                                                               *)
(*   1. Disjoint trajectory-level train/valid/test split (zero leakage)    *)
(*   2. Gradient accumulation completeness (every backward is stepped)     *)
(*   3. Validation loss weighting & monotonic best-checkpoint tracking     *)
(*   4. Serialized checkpoint always has graph cleared (deleteGraph)       *)
(*   5. Scheduler called at most once per completed epoch                  *)
(***************************************************************************)

EXTENDS Naturals, FiniteSets

CONSTANTS
    NBatch,            \* Total number of simulated trajectories (e.g., 6)
    NValid,            \* Number of validation trajectories (e.g., 3)
    NTest,             \* Number of test trajectories (e.g., 0 or 1)
    NumMinibatches,    \* Number of training minibatches per epoch (e.g., 5)
    AccumSteps,        \* N_train_minibatch_integrated (e.g., 2)
    MaxEpochs,         \* Total epochs (e.g., 2)
    LossDomain         \* Finite discrete set of possible validation losses (e.g., 1..4)

ASSUME NBatch \in Nat /\ NValid \in Nat /\ NTest \in Nat
ASSUME NValid + NTest < NBatch
ASSUME NumMinibatches \in Nat /\ NumMinibatches >= 1
ASSUME AccumSteps \in Nat /\ AccumSteps >= 1
ASSUME MaxEpochs \in Nat /\ MaxEpochs >= 1

VARIABLES
    stage,                 \* "SIMULATE" | "SPLIT" | "TRAIN_EPOCH" | "TRAIN_FLUSH"
                           \* | "VALIDATE" | "CHECKPOINT" | "DONE"
    trainBatches,          \* Subset of 1..NBatch
    validBatches,          \* Subset of 1..NBatch
    testBatches,           \* Subset of 1..NBatch

    epoch,                 \* 0..MaxEpochs
    iMinibatch,            \* 0..NumMinibatches
    flgZeroGrad,           \* BOOLEAN
    unflushedGrads,        \* Nat: number of backward() calls since last step()
    totalBackwards,        \* Nat: cumulative backward() calls
    totalSteps,            \* Nat: cumulative optimizer.step() calls
    schedulerSteps,        \* Nat: cumulative scheduler.step() calls

    currentValidLoss,      \* 0 (unset) or element of LossDomain
    bestValidLoss,         \* MaxLoss + 1 (represents +inf) or element of LossDomain
    checkpointSaved,       \* BOOLEAN
    checkpointGraphCleared,\* BOOLEAN: TRUE iff deleteGraph() ran before dump
    modelHasGraph          \* BOOLEAN: whether live model currently holds a graph

vars == << stage, trainBatches, validBatches, testBatches, epoch, iMinibatch,
           flgZeroGrad, unflushedGrads, totalBackwards, totalSteps,
           schedulerSteps, currentValidLoss, bestValidLoss, checkpointSaved,
           checkpointGraphCleared, modelHasGraph >>

InfLoss == 999

TypeOK ==
    /\ stage \in {"SIMULATE", "SPLIT", "TRAIN_EPOCH", "TRAIN_FLUSH",
                  "VALIDATE", "CHECKPOINT", "DONE"}
    /\ trainBatches \subseteq (1..NBatch)
    /\ validBatches \subseteq (1..NBatch)
    /\ testBatches \subseteq (1..NBatch)
    /\ epoch \in 0..MaxEpochs
    /\ iMinibatch \in 0..NumMinibatches
    /\ flgZeroGrad \in BOOLEAN
    /\ unflushedGrads \in 0..AccumSteps
    /\ totalBackwards \in Nat
    /\ totalSteps \in Nat
    /\ schedulerSteps \in 0..MaxEpochs
    /\ currentValidLoss \in (LossDomain \cup {0})
    /\ bestValidLoss \in (LossDomain \cup {InfLoss})
    /\ checkpointSaved \in BOOLEAN
    /\ checkpointGraphCleared \in BOOLEAN
    /\ modelHasGraph \in BOOLEAN

Init ==
    /\ stage = "SIMULATE"
    /\ trainBatches = {}
    /\ validBatches = {}
    /\ testBatches = {}
    /\ epoch = 0
    /\ iMinibatch = 0
    /\ flgZeroGrad = TRUE
    /\ unflushedGrads = 0
    /\ totalBackwards = 0
    /\ totalSteps = 0
    /\ schedulerSteps = 0
    /\ currentValidLoss = 0
    /\ bestValidLoss = InfLoss
    /\ checkpointSaved = FALSE
    /\ checkpointGraphCleared = TRUE
    /\ modelHasGraph = FALSE

\* Step 1: Run SDE simulation (or skipSimulate) and save trajectories
FinishSimulate ==
    /\ stage = "SIMULATE"
    /\ stage' = "SPLIT"
    /\ modelHasGraph' = FALSE
    /\ UNCHANGED << trainBatches, validBatches, testBatches, epoch, iMinibatch,
                    flgZeroGrad, unflushedGrads, totalBackwards, totalSteps,
                    schedulerSteps, currentValidLoss, bestValidLoss,
                    checkpointSaved, checkpointGraphCleared >>

\* Step 2: Partition trajectories into disjoint train / valid / test subsets
SplitDataset ==
    /\ stage = "SPLIT"
    /\ \E tr, va, te \in SUBSET (1..NBatch) :
        /\ Cardinality(va) = NValid
        /\ Cardinality(te) = NTest
        /\ Cardinality(tr) = NBatch - NValid - NTest
        /\ tr \cap va = {}
        /\ tr \cap te = {}
        /\ va \cap te = {}
        /\ tr \cup va \cup te = (1..NBatch)
        /\ trainBatches' = tr
        /\ validBatches' = va
        /\ testBatches' = te
    /\ stage' = "TRAIN_EPOCH"
    /\ epoch' = 0
    /\ iMinibatch' = 0
    /\ flgZeroGrad' = TRUE
    /\ unflushedGrads' = 0
    /\ UNCHANGED << totalBackwards, totalSteps, schedulerSteps,
                    currentValidLoss, bestValidLoss, checkpointSaved,
                    checkpointGraphCleared, modelHasGraph >>

\* Step 3: Execute one training minibatch with gradient accumulation
TrainMinibatch ==
    /\ stage = "TRAIN_EPOCH"
    /\ iMinibatch < NumMinibatches
    /\ LET nextIdx == iMinibatch + 1
           didZero == flgZeroGrad
           gradsAfterBackward == (IF didZero THEN 0 ELSE unflushedGrads) + 1
           doStep == (nextIdx % AccumSteps = 0)
       IN
       /\ iMinibatch' = nextIdx
       /\ totalBackwards' = totalBackwards + 1
       /\ modelHasGraph' = TRUE
       /\ IF doStep THEN
              /\ totalSteps' = totalSteps + 1
              /\ unflushedGrads' = 0
              /\ flgZeroGrad' = TRUE
          ELSE
              /\ totalSteps' = totalSteps
              /\ unflushedGrads' = gradsAfterBackward
              /\ flgZeroGrad' = FALSE
       /\ stage' = IF nextIdx = NumMinibatches THEN "TRAIN_FLUSH" ELSE "TRAIN_EPOCH"
    /\ UNCHANGED << trainBatches, validBatches, testBatches, epoch,
                    schedulerSteps, currentValidLoss, bestValidLoss,
                    checkpointSaved, checkpointGraphCleared >>

\* Step 4: Tail-step flush at end of epoch if NumMinibatches % AccumSteps > 0
FlushAndSchedule ==
    /\ stage = "TRAIN_FLUSH"
    /\ IF (iMinibatch % AccumSteps) > 0 THEN
           /\ totalSteps' = totalSteps + 1
           /\ unflushedGrads' = 0
       ELSE
           /\ totalSteps' = totalSteps
           /\ unflushedGrads' = unflushedGrads
    /\ schedulerSteps' = schedulerSteps + 1
    /\ stage' = "VALIDATE"
    /\ UNCHANGED << trainBatches, validBatches, testBatches, epoch, iMinibatch,
                    flgZeroGrad, totalBackwards, currentValidLoss,
                    bestValidLoss, checkpointSaved, checkpointGraphCleared,
                    modelHasGraph >>

\* Step 5: Compute weighted validation loss across valid_loader under no_grad
RunValidation ==
    /\ stage = "VALIDATE"
    /\ \E vloss \in LossDomain :
        currentValidLoss' = vloss
    /\ modelHasGraph' = TRUE
    /\ stage' = "CHECKPOINT"
    /\ UNCHANGED << trainBatches, validBatches, testBatches, epoch, iMinibatch,
                    flgZeroGrad, unflushedGrads, totalBackwards, totalSteps,
                    schedulerSteps, bestValidLoss, checkpointSaved,
                    checkpointGraphCleared >>

\* Step 6: Save best checkpoint (with deleteGraph before cloudpickle.dump)
MaybeCheckpoint ==
    /\ stage = "CHECKPOINT"
    /\ IF currentValidLoss < bestValidLoss THEN
           /\ bestValidLoss' = currentValidLoss
           /\ checkpointSaved' = TRUE
           /\ modelHasGraph' = FALSE
           /\ checkpointGraphCleared' = TRUE
       ELSE
           /\ bestValidLoss' = bestValidLoss
           /\ checkpointSaved' = checkpointSaved
           /\ modelHasGraph' = modelHasGraph
           /\ checkpointGraphCleared' = checkpointGraphCleared
    /\ IF epoch + 1 < MaxEpochs THEN
           /\ epoch' = epoch + 1
           /\ iMinibatch' = 0
           /\ flgZeroGrad' = TRUE
           /\ stage' = "TRAIN_EPOCH"
       ELSE
           /\ epoch' = epoch + 1
           /\ stage' = "DONE"
           /\ UNCHANGED << iMinibatch, flgZeroGrad >>
    /\ UNCHANGED << trainBatches, validBatches, testBatches, unflushedGrads,
                    totalBackwards, totalSteps, schedulerSteps, currentValidLoss >>

DoneStutter ==
    /\ stage = "DONE"
    /\ UNCHANGED vars

Next ==
    \/ FinishSimulate
    \/ SplitDataset
    \/ TrainMinibatch
    \/ FlushAndSchedule
    \/ RunValidation
    \/ MaybeCheckpoint
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Safety Invariants *)

\* Inv1: Train, valid, test trajectory partitions are strictly pairwise disjoint
Inv_NoDataLeakage ==
    (stage \notin {"SIMULATE", "SPLIT"}) =>
        /\ trainBatches \cap validBatches = {}
        /\ trainBatches \cap testBatches = {}
        /\ validBatches \cap testBatches = {}
        /\ trainBatches \cup validBatches \cup testBatches = (1..NBatch)

\* Inv2: Every gradient computed in an epoch is applied before validation begins
Inv_NoLostGradients ==
    (stage \in {"VALIDATE", "CHECKPOINT", "DONE"}) => (unflushedGrads = 0)

\* Inv3: Accumulated gradients never exceed AccumSteps
Inv_AccumBounds ==
    unflushedGrads <= AccumSteps

\* Inv4: Once at least one epoch completes validation+checkpoint, bestValidLoss < InfLoss
Inv_CheckpointSavedAfterFirstEpoch ==
    (epoch >= 1) => (checkpointSaved /\ bestValidLoss \in LossDomain)

\* Inv5: Serialized checkpoint never contains an uncleared live graph reference
Inv_CheckpointGraphClean ==
    checkpointSaved => checkpointGraphCleared

\* Inv6: Scheduler steps match completed epochs
Inv_SchedulerExact ==
    /\ (stage \in {"VALIDATE", "CHECKPOINT"}) => (schedulerSteps = epoch + 1)
    /\ (stage = "DONE") => (schedulerSteps = MaxEpochs)

=============================================================================
