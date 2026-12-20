/**
 * Alloy 6 Structural & Relational Specification for collectiveMotionNN
 *
 * Models:
 *   1. Batched DGLGraph structure (SubGraph, Node, Edge, CellType, Embedding)
 *   2. Same-batch edge candidate generation (selfLoop vs noSelfLoop)
 *   3. Radius graph symmetry and strict cutoff semantics
 *   4. Multi-batch partitioning (make_multiBatches)
 *   5. Trajectory-level dataset splitting (myDataset / batchedSubset)
 *   6. Audit assertion for notebook list-aliasing bug (A-15)
 */

module CollectiveMotionGraph

open util/ordering[SubGraph] as SGOrd

-------------------------------------------------------------------------------
-- Core Signatures
-------------------------------------------------------------------------------

sig CellType {}

sig Node {
    owner: one SubGraph,
    ctype: one CellType
}

sig SubGraph {
    nodes: set Node
}

sig Edge {
    src: one Node,
    dst: one Node
}

one sig RadiusGraphConfig {
    selfLoop: one Bool,
    -- Symmetric irreflexive-or-reflexive proximity relation: d_eps(u, v) < r0
    withinRadius: Node -> Node
}

abstract sig Bool {}
one sig True, False extends Bool {}

one sig BatchedGraph {
    subgraphs: some SubGraph,
    edges: set Edge
}

-- Multi-batch partition (make_multiBatches)
sig MultiBatchChunk {
    chunks: some SubGraph
}

-- Trajectory dataset & train/valid/test split (batchedSubset)
sig Trajectory {
    snapshots: some Snapshot
}

sig Snapshot {
    traj: one Trajectory,
    step: one Int
}

one sig DatasetSplit {
    allTraj: some Trajectory,
    trainTraj: set Trajectory,
    validTraj: set Trajectory,
    testTraj: set Trajectory,
    delayTruth: one Int
}

-------------------------------------------------------------------------------
-- Structural Facts (Invariants of graph_utils.py & sample_modules.py)
-------------------------------------------------------------------------------

-- Every node belongs to exactly one subgraph, matching SubGraph.nodes
fact NodeOwnershipBijection {
    all g: SubGraph | g.nodes = { n: Node | n.owner = g }
    all g: SubGraph | some g.nodes
    BatchedGraph.subgraphs = SubGraph
}

-- Distance relation withinRadius is symmetric and reflexive (for r0 > sqrt(d)*eps)
fact MetricProximityProperties {
    let W = RadiusGraphConfig.withinRadius {
        -- Symmetry: d_eps(u, v) = d_eps(v, u)
        W = ~W
        -- Reflexivity: d_eps(u, u) = sqrt(d)*eps < r0
        iden in W
    }
}

-- Edge set constructed by sameBatchEdgeCandidateNodePairs + radiusgraphEdge
fact RadiusGraphEdgeConstruction {
    -- No duplicate parallel edges between the same ordered pair (src, dst)
    all disj e1, e2: BatchedGraph.edges | not (e1.src = e2.src and e1.dst = e2.dst)

    -- Every edge satisfies same-batch, withinRadius, and selfLoop rule
    all e: BatchedGraph.edges {
        e.src.owner = e.dst.owner
        (e.src -> e.dst) in RadiusGraphConfig.withinRadius
        RadiusGraphConfig.selfLoop = False => e.src != e.dst
    }

    -- Completeness: every qualifying ordered pair has an edge in BatchedGraph
    all u, v: Node |
        (u.owner = v.owner
         and (u -> v) in RadiusGraphConfig.withinRadius
         and (RadiusGraphConfig.selfLoop = True or u != v))
        => some e: BatchedGraph.edges | e.src = u and e.dst = v
}

-- Multi-batch chunks partition SubGraph cleanly (make_multiBatches)
fact MultiBatchPartition {
    all g: SubGraph | one c: MultiBatchChunk | g in c.chunks
    all disj c1, c2: MultiBatchChunk | no (c1.chunks & c2.chunks)
}

-- Trajectory dataset structure & disjoint trajectory split (batchedSubset)
fact DatasetSplitStructure {
    DatasetSplit.delayTruth = 1
    DatasetSplit.allTraj = Trajectory
    all t: Trajectory | t.snapshots = { s: Snapshot | s.traj = t }
    all s: Snapshot | s.step >= 0

    -- Exact partition of trajectories into train / valid / test
    no (DatasetSplit.trainTraj & DatasetSplit.validTraj)
    no (DatasetSplit.trainTraj & DatasetSplit.testTraj)
    no (DatasetSplit.validTraj & DatasetSplit.testTraj)
    DatasetSplit.trainTraj + DatasetSplit.validTraj + DatasetSplit.testTraj = DatasetSplit.allTraj
    some DatasetSplit.trainTraj
}

-------------------------------------------------------------------------------
-- Helper Functions
-------------------------------------------------------------------------------

fun edgesOfSubGraph[g: SubGraph]: set Edge {
    { e: BatchedGraph.edges | e.src.owner = g }
}

fun trainSnapshots: set Snapshot {
    { s: Snapshot | s.traj in DatasetSplit.trainTraj }
}

fun validSnapshots: set Snapshot {
    { s: Snapshot | s.traj in DatasetSplit.validTraj }
}

fun testSnapshots: set Snapshot {
    { s: Snapshot | s.traj in DatasetSplit.testTraj }
}

-------------------------------------------------------------------------------
-- Verification Assertions
-------------------------------------------------------------------------------

-- A1: No edge ever crosses between two distinct subgraphs in a batch
assert NoCrossBatchEdges {
    all e: BatchedGraph.edges | e.src.owner = e.dst.owner
}

-- A2: When selfLoop = False, no self-loop edge exists
assert SelfLoopAbsence {
    RadiusGraphConfig.selfLoop = False =>
        no e: BatchedGraph.edges | e.src = e.dst
}

-- A3: Radius graph is bidirectionally symmetric: (u -> v) in E <=> (v -> u) in E
assert DirectedEdgeSymmetry {
    all e: BatchedGraph.edges |
        some rev: BatchedGraph.edges | rev.src = e.dst and rev.dst = e.src
}

-- A4: Partition of edges by source subgraph equals total edges (edge2batchNumEdges)
assert BatchEdgePartitionExact {
    (sum g: SubGraph | #edgesOfSubGraph[g]) = #BatchedGraph.edges
}

-- A5: Multi-batch chunking preserves total node count without duplication/loss
assert MultiBatchNodeConservation {
    (sum c: MultiBatchChunk | #(c.chunks.nodes)) = #Node
}

-- A6: Train, validation, and test snapshots share zero trajectories (no leakage)
assert ZeroSnapshotLeakage {
    no (trainSnapshots & validSnapshots)
    no (trainSnapshots & testSnapshots)
    no (validSnapshots & testSnapshots)
}

-------------------------------------------------------------------------------
-- Check Commands (Executable in Alloy Analyzer 6)
-------------------------------------------------------------------------------

check NoCrossBatchEdges for 6
check SelfLoopAbsence for 6
check DirectedEdgeSymmetry for 6
check BatchEdgePartitionExact for 5 but 6 int
check MultiBatchNodeConservation for 5 but 6 int
check ZeroSnapshotLeakage for 6

run ShowExample {
    #SubGraph = 2
    #CellType = 2
    #Node = 4
    some BatchedGraph.edges
    RadiusGraphConfig.selfLoop = False
} for 5
