# `collectiveMotionNN` 包括的ソフトウェア・数理仕様書

> **対象リポジトリ**: `collectiveMotionNN` (v0.0.1)
> **論文対応**: *"Integrating GNN and Neural ODEs for Estimating Two-Body Interactions in Mixed-Species Collective Motion"* (NeurIPS 2024 投稿版公式実装)
> **目的**: リポジトリ内の全実装（コアライブラリ・2つの物理/学習例・評価ノートブック）を、数理モデル・ソフトウェアアーキテクチャ・データ契約・状態遷移・および現行実装と理想仕様の差分（欠陥監査）まで網羅して仕様化する。

---

## 目次

1. [システム概要とアーキテクチャ](#1-システム概要とアーキテクチャ)
2. [コアライブラリ仕様 (`collectiveMotionNN/`)](#2-コアライブラリ仕様-collectivemotionnn)
   - 2.1 [`utils.py`](#21-utilspy)
   - 2.2 [`graph_utils.py`](#22-graph_utilspy)
   - 2.3 [`wrapper_modules.py`](#23-wrapper_modulespy)
   - 2.4 [`sample_modules.py`](#24-sample_modulespy)
3. [ベンチマークモデル1: 調和相互作用モデル (`springPotentialModel*`)](#3-ベンチマークモデル1-調和相互作用モデル-springpotentialmodel)
4. [ベンチマークモデル2: 異種混合集団運動モデル (`multitypedCollectiveMotion*`)](#4-ベンチマークモデル2-異種混合集団運動モデル-multitypedcollectivemotion)
5. [学習・再シミュレーション・評価パイプライン仕様](#5-学習再シミュレーション評価パイプライン仕様)
6. [データ形式・テンソル形状不変条件・I/O 契約](#6-データ形式テンソル形状不変条件io-契約)
7. [対称性・保存則・数理的性質](#7-対称性保存則数理的性質)
8. [現行実装の欠陥・仕様乖離監査 (Implementation Audit)](#8-現行実装の欠陥仕様乖離監査-implementation-audit)
9. [形式手法アーティファクトとの対応表](#9-形式手法アーティファクトとの対応表)

---

## 1. システム概要とアーキテクチャ

`collectiveMotionNN` は、多粒子系の集団運動データ（粒子軌跡）から、粒子間の2体相互作用（edge-level message）と1体ダイナミクス（node-level self-term）を **Graph Neural Network (GNN)** と **Neural ODE / SDE** を統合してノンパラメトリックに推定するための PyTorch + DGL ベースのフレームワークである。

### 1.1 レイヤ構成とモジュール依存関係

```mermaid
flowchart TD
    subgraph Core["コアライブラリ (collectiveMotionNN/)"]
        UT["utils.py<br/>周期距離・ScalingLayer・勾配ノルム・CLI/IO補助"]
        GU["graph_utils.py<br/>バッチ辺候補・edgeRefresh・ndata変換"]
        WM["wrapper_modules.py<br/>dynamicGODEwrapper / dynamicGSDEwrapper / dynamicGNDEmodule"]
        SM["sample_modules.py<br/>radiusgraphEdge・distanceSigmoid・Jeffreys発散スコア"]
        UT --> GU
        UT --> WM
        GU --> WM
        UT --> SM
        GU --> SM
        WM --> SM
    end

    subgraph Bench1["調和相互作用モデル (Harmonic Interaction)"]
        SPM["examples/springPotentialModel.py<br/>springPotential・4種interactionModule・Dataset・Loss"]
        SPML["examples/springPotentialModel_nonParametric2DFullODELearn_optimizers.py<br/>SDE生成 + NeuralODE学習"]
        SPMR["examples/springPotentialModel_reSimulate.py<br/>学習済モデルによるODE/SDE再シミュレーション"]
        SPM --> SPML
        SPM --> SPMR
    end

    subgraph Bench2["異種混合集団運動モデル (Mixed-Species)"]
        MCMF["examples/multitypedCollectiveMotionFunctions.py<br/>Bessel K_n・CF/CIL/Chem・2Dsym(SE2同変)NN・thetaLoss"]
        MCMU["examples/multitypedCollectiveMotion_utils.py<br/>グラフ初期化・SDE/ODE実行・Dataset/classify・Loss構築"]
        MCML["examples/multitypedCollectiveMotion_nonParametricODE2Dsym_clarified.py<br/>SDE生成 + 2Dsym NeuralODE学習"]
        MCMR["examples/multitypedCollectiveMotion_reSimulate.py<br/>学習済モデルによる再シミュレーション"]
        MCMF --> MCMU
        MCMF --> MCML
        MCMU --> MCML
        MCMU --> MCMR
    end

    subgraph NB["実験・評価ノートブック (notebooks/)"]
        NB1["harmonic_interaction_model*.ipynb (5本)"]
        NB2["mixed_species_model*.ipynb (5本)"]
    end

    Core --> Bench1
    Core --> Bench2
    Bench1 --> NB1
    Bench2 --> NB2
```

### 1.2 外部依存パッケージ (`setup.cfg`)

| パッケージ | 役割 |
|---|---|
| `torch` | テンソル演算・自動微分・ニューラルネットワーク (`nn.Module`) |
| `dgl` (別途手動インストール) | 動的グラフ構造 (`DGLGraph`), バッチ化 (`dgl.batch` / `dgl.unbatch`), メッセージパッシング (`update_all`), `GraphDataLoader` |
| `torchsde` | グラウンドトゥルース軌跡生成および SDE 再シミュレーション (`sdeint`, `BrownianInterval`) |
| `torchdyn` | 連続時間 Neural ODE 積分 (`torchdyn.core.NeuralODE`) |
| `torch-optimizer` (`t_opt`) | 最適化器（論文再現標準は `Lamb`） |
| `scipy` | 第2種変形ベッセル関数 $K_n$ (`scipy.special.kn`) |
| `cloudpickle` | 動的メソッド束縛を含むモデル全体のシリアライズ／デシリアライズ |
| `numpy` | パラメータ・実行時間・学習率履歴の保存、インデックス計算 |

---

## 2. コアライブラリ仕様 (`collectiveMotionNN/`)

### 2.1 `utils.py`

ファイル: `collectiveMotionNN/utils.py` (155行)

#### 2.1.1 距離ベクトル計算 (`euclidDistance_nonPeriodic`, `euclidDistance_periodic`)

- **`euclidDistance_nonPeriodic.forward(r_target, r_zero)`**
  $$\Delta \mathbf{r} = \mathbf{r}_{\text{target}} - \mathbf{r}_{\text{zero}} \in \mathbb{R}^{\cdots \times d}$$
- **`euclidDistance_periodic(periodicLength).forward(r_target, r_zero)`**
  各座標軸（またはスカラー周期長 $L > 0$）に対して最小像規則 (Minimum Image Convention) を適用する：
  $$\mathbf{u} = (\mathbf{r}_{\text{target}} - \mathbf{r}_{\text{zero}}) \bmod L \in [0, L)^d$$
  $$\Delta \mathbf{r}_{\text{MIC}} = \mathbf{u} - \mathbb{I}(\mathbf{u} > L/2) \cdot L \in \left(-\frac{L}{2}, \frac{L}{2}\right]^d$$
  - **形式的不変条件**:
    1. 値域: $\forall k,\ -\frac{L}{2} < (\Delta \mathbf{r}_{\text{MIC}})_k \le \frac{L}{2}$
    2. 周期平行移動不変性: $\forall \mathbf{m} \in \mathbb{Z}^d,\ \Delta \mathbf{r}_{\text{MIC}}(\mathbf{a} + L\mathbf{m}, \mathbf{b}) = \Delta \mathbf{r}_{\text{MIC}}(\mathbf{a}, \mathbf{b})$
    3. 境界カットローカス非対称性（既知性質）: $a_k - b_k \equiv \pm L/2 \pmod L$ のとき、$\Delta r_{\text{MIC}}(a, b) = +L/2 = \Delta r_{\text{MIC}}(b, a)$ となり反交換律が破れる（測度0集合）。
  - **実装注意点**: `self.periodicLength` は `register_buffer` ではなく通常属性として保持されるため、`.to(device)` で自動転送されない（[監査項目 A-01](#8-現行実装の欠陥仕様乖離監査-implementation-audit)）。

#### 2.1.2 `scalingLayer(bias_dim=None)`

学習可能な正の指数スケーリング層（および任意バイアス）：
$$y(\mathbf{x}) = \begin{cases} \exp(\log\alpha)\,\mathbf{x} & (\text{bias\_dim} = \text{None}) \\ \exp(\log\alpha)\,\mathbf{x} + \mathbf{b} & (\text{bias\_dim} = d_{\text{out}}) \end{cases}$$
- パラメータ: `log_alpha` $\in \mathbb{R}^1$（初期値 $\mathcal{U}(0,1)$）、`bias` $\in \mathbb{R}^{d_{\text{out}}}$（任意）。
- 論文設定では `NNreset_others_method='constant_'`, `NNreset_others_args={'val': -20.0}` により `log_alpha = -20.0` に初期化され、初期スケールは $\alpha_0 = e^{-20} \approx 2.061 \times 10^{-9} > 0$ となる（学習初期の ODE 発散防止）。

#### 2.1.3 その他の補助ユーティリティ

| シンボル | 仕様 | 備考 |
|---|---|---|
| `variableInitializer(val, defaultVal)` | `defaultVal if val is None else val` | デフォルト引数解決 |
| `extractBrownian(bm, tW, device='cpu')` | `BrownianInterval` の増分を累積和し $B_{t_k}$ を生成 (`B_t[0]=0`) | shape `[len(tW), *bm.size()]` |
| `getArgs()` | 呼び出し元フレームの仮引数辞書を `inspect` で取得 | 実験パラメータ保存用 |
| `dict2txt(savePath, savedDict)` | `key, val` 形式で UTF-8 テキスト出力 | パラメータログ |
| `append_to_file(file_path, new_line)` | 全文読込＋改行追記で上書き保存 | $O(N_{\text{epochs}}^2)$ I/O |
| `flattenInList(x, sample)` | `x` を1次元化。`x is None` なら `torch.empty([1], ...)` を返す | **未初期化メモリ欠陥 [A-02]** |
| `loss_grad_norm(loss, params, p_GR)` | $\nabla_\theta \mathcal{L}$ の $L_p$ ノルム (`create_graph=True`) | 未使用の正則化補助 |
| `getArgs_from_func(func)` / `function_factory` / `main_parser` | 動的関数生成・パーサ構築補助 | **`main_parser.make()` 欠陥 [A-03]** |

---

### 2.2 `graph_utils.py`

ファイル: `collectiveMotionNN/graph_utils.py` (275行)

バッチ化された `DGLGraph` 上で、バッチ境界を跨がない動的辺更新とキャッシュ制御を提供する中核モジュール。

#### 2.2.1 バッチ添字演算仕様

バッチサイズ $B$、各サブグラフ $b \in \{0,\dots,B-1\}$ のノード数を $n_b = \text{bnn}[b] \ge 0$、総ノード数を $N = \sum_{b=0}^{B-1} n_b$ とする。累積和 $E_b = \sum_{k=0}^{b} n_k$、開始添字 $S_b = E_b - n_b$（$S_0 = 0, E_{B-1} = N$）と定義する。

1. **`nodeIDrange_eachBatch(bg)`**: shape $(B, 2)$ のテンソル $[(S_b, E_b)]_{b=0}^{B-1}$ を返す。
2. **`sameBatchEdgeCandidateNodePairs_selfloop(bg)`**:
   $$C_{\text{self}} = \bigcup_{b=0}^{B-1} \{S_b, \dots, E_b - 1\}^2, \quad |C_{\text{self}}| = \sum_{b=0}^{B-1} n_b^2$$
   同時に各ペア $(u, v)$ の自己ループフラグ $\mathbb{I}(u = v)$ を返す。
3. **`sameBatchEdgeCandidateNodePairs_noSelfloop(bg)`**:
   $$C_{\text{noSelf}} = \bigcup_{b=0}^{B-1} \{(u, v) \in [S_b, E_b)^2 \mid u \neq v\}, \quad |C_{\text{noSelf}}| = \sum_{b=0}^{B-1} n_b(n_b - 1)$$
4. **`edge2batchNumEdges(edges, bnn)`**:
   各辺 $e = (u_e, v_e)$ の始点 $u_e$ に対し、所属バッチIDを
   $$\text{batch}(u_e) = |\{b \in \{0,\dots,B-1\} \mid u_e \ge E_b\}|$$
   で算出し、`bincount(minlength=B)` により各バッチの辺数ベクトル $\text{bne} \in \mathbb{Z}_{\ge 0}^B$ を返す。
   - **前提条件**: $0 \le u_e < N$ かつ $u_e, v_e$ が同一バッチに属すること（`sameBatchEdgeCandidateNodePairs_*` が保証）。
5. **`update_edges(g, edges)`**:
   `bnn` を保存し、既存全辺を削除後、新辺 `edges` を追加し、`set_batch_num_nodes(bnn)` と `set_batch_num_edges(bne)` を再設定する。
6. **`make_multiBatches(bg, N_multiBatch)`**:
   $B$ 個のサブグラフを `dgl.unbatch(bg)` で分解し、連続する最大 $M = N_{\text{multiBatch}}$ 個ずつのサブバッチに再バッチ化する（分割数 $\lceil B / M \rceil$）。

#### 2.2.2 動的辺更新器 `edgeRefresh(nn.Module)`

ODE/SDE ソルバの右辺評価 $f(t, x)$ のたびに呼ばれ、粒子状態 $x$ の変化に応じてグラフの辺構造を再構築するステートフルモジュール。

- **内部状態変数**:
  - `graph`: 最後に保持した `DGLGraph`（初期は未定義、`deleteGraphs()` 後は `None`）
  - `score`: 直近の辺スコア（`returnScore=True` のとき）
  - `processedScore`: 時刻単調増加ステップごとに累積されたスコア列（初期値 `[]`）
  - `lastScoreCalculationTime`: 最後にスコア累積した時刻（初期値 `0`）
  - モードフラグ: `forceUpdate` $\in \{\text{False}, \text{True}\}$、`returnScore` $\in \{\text{False}, \text{True}\}$、`N_multiBatch` $\in \mathbb{Z}_{\ge 1}$
  - スキップ許容誤差: `rtol = 1e-5`, `atol = 1e-8`, `equal_nan = True`

- **状態遷移規則**:
  1. **初期化 `createEdge(gr, score=None, ps=None, t=None, args=None)`**:
     - `self.graph <- gr`
     - `out <- self.update_adjacency(gr, args)`（辺集合を再構築）
     - `resetScores(score or out[1], ps or [], t or 0)`
     - 返り値: 更新後グラフ `out[0]`
     - ※ 注意: `self.graph` 自体は `gr`（更新前参照、ただし `update_edges` によりインプレース更新される場合と `dgl.batch(gs)` で新オブジェクトになる場合がある！ `dgl.batch` は新グラフを生成するため、`createEdge` 直後の `self.graph` は旧エッジのまま残る潜在不整合がある [A-04]）。
  2. **通常評価 `forward_noForceUpdate(t, gr, dynamicVariable, ndataInOutModule, args=None)`**:
     - `judge_skipUpdate(self.graph, dynamicVariable, ...)` が `True`（すなわち `torch.allclose(ndataInOutModule.output(self.graph), dynamicVariable, rtol, atol, equal_nan)` が成立）ならば辺更新を**スキップ**し `gr` をそのまま返す。
     - `False` ならば `forward_forceUpdate` を実行する。
  3. **強制評価 `forward_forceUpdate(t, gr, dynamicVariable, ndataInOutModule, args=None)`**:
     - `gr` のノード特徴量を `dynamicVariable` で上書き（`ndataInOutModule.input`）
     - `out = self.update_adjacency(gr, args)` を実行
     - `returnScore=True` かつ `t > self.lastScoreCalculationTime` のときのみ:
       $$\text{processedScore}' = \text{scoreIntegrationModule}\big(\text{scorePostProcessModule}(\text{score}, \text{out}[1]),\, \text{processedScore}\big)$$
       $$\text{score}' = \text{out}[1], \quad \text{lastScoreCalculationTime}' = t$$
     - `self.graph <- out[0]` を保存し返却する。
  4. **解放 `deleteGraphs()`**:
     - `self.graph = None`, `resetScores()`（チェックポイント保存前のメモリ解放用）。

#### 2.2.3 ノード特徴量入出力アダプタ (`singleVariableNdataInOut`, `multiVariableNdataInOut`)

フラットな状態テンソル $X \in \mathbb{R}^{N \times D}$ と `g.ndata` 辞書間の双方向射影（bijection）：
- `singleVariableNdataInOut(name)`: `g.ndata[name] <-> X`
- `multiVariableNdataInOut(names, dims)`:
  `variableIndices` $= [0, d_0, d_0+d_1, \dots, \sum_k d_k]$ とし、
  - `input(g, X)`: 各 $k$ について `g.ndata[names[k]] = X[..., I_k : I_{k+1}]`
  - `output(g)`: `torch.cat([g.ndata[name] for name in names], dim=-1)`
  - **可逆性不変条件**: $\text{output}(\text{input}(g, X)) = X$（ただし $X.\text{shape}[-1] = \sum_k d_k$）。

#### 2.2.4 `make_disconnectedGraph(dynamicVariable, ndataInOutModule, staticVariables=None)`

$N = \text{dynamicVariable.shape}[0]$ ノード・0エッジの空グラフを生成し、動的特徴量および任意静的特徴量（例: `celltype`）を `g.ndata` に格納して返す。

---

### 2.3 `wrapper_modules.py`

ファイル: `collectiveMotionNN/wrapper_modules.py` (133行)

Neural ODE (`torchdyn`) および Neural SDE (`torchsde`) ソルバの標準インタフェース $(t, x) \mapsto \dot{x}$ とグラフ計算モジュールを橋渡しするラッパ群。

```mermaid
sequenceDiagram
    participant Solver as ODE/SDE Solver (torchdyn / torchsde)
    participant Wrap as dynamicGODEwrapper / dynamicGSDEwrapper
    participant GNDE as dynamicGNDEmodule
    participant Ref as edgeRefresh
    participant Calc as calc_module (GNN / Physics)

    Solver->>Wrap: forward(t, x) / f(t, x)
    Wrap->>GNDE: f(t, x, self.graph, ndataInOutModule, args)
    GNDE->>Ref: edgeRefresher(t, gr, x, ndataInOutModule, args)
    alt judge_skipUpdate == True & !forceUpdate
        Ref-->>GNDE: gr (キャッシュ再利用)
    else 辺更新実行
        Ref->>Ref: ndataInOutModule.input(gr, x)
        Ref->>Ref: update_adjacency (unbatch -> edgeConditionModule -> update_edges -> batch)
        Ref->>Ref: postProcess(out, t)
        Ref-->>GNDE: updated gr
    end
    GNDE->>Calc: calc_module.f(t, gr, args)
    Calc->>Calc: g.update_all(calc_message, aggregate_message) + self-term
    Calc-->>GNDE: gr (derivative stored in ndata)
    GNDE-->>Wrap: gr
    Wrap->>Wrap: derivativeInOutModule.output(self.graph)
    Wrap-->>Solver: dx/dt tensor
```

#### 2.3.1 クラス契約

- **`dynamicGODEwrapper`**:
  - フィールド: `dynamicGNDEmodule`, `graph`, `ndataInOutModule` (既定 `'x'`), `derivativeInOutModule` (既定 `'v'`).
  - `__init__` 末尾で即座に `self.edgeInitialize(args)` を呼ぶ（ゆえに `graph` は非 `None` であることが実質的前提条件）。
  - `forward(t, x, args=None)` は `self.graph` を更新し、`derivativeInOutModule.output(self.graph)` を返す。
- **`dynamicGSDEwrapper(dynamicGODEwrapper)`**:
  - 追加フィールド: `noiseInOutModule` (既定 `'sigma'`), `noise_type` (既定 `'general'`), `sde_type` (既定 `'ito'`).
  - `f(t, x, args=None)` はドリフト項（`self.forward` に委譲）。
  - `g(t, x, args=None)` は拡散項（`dynamicGNDEmodule.g` を呼び `noiseInOutModule.output(self.graph)` を返す）。
- **`dynamicGNDEmodule`**:
  - `calc_module` と `edgeRefresh` を内包。
  - `edgeInitialize(gr, args=None)` は `self.edgeRefresher.createEdge(gr, args)` を呼ぶ（**位置引数ミスマッチ欠陥 [A-05]**）。
  - `f`, `g` 呼び出し毎に `torch.cuda.empty_cache()` を実行後、`edgeRefresher` → `calc_module.{f,g}` を適用。
- **`edgeScoreCalculationModule`**:
  - `returnScore` フラグに応じて `self.forward` を `forward_score` / `forward_noScore` に動的切替。
  - `multiBatch` のデフォルト値が `1`（truthy）である点に注意（[A-06]）。

---

### 2.4 `sample_modules.py`

ファイル: `collectiveMotionNN/sample_modules.py` (236行)

#### 2.4.1 半径グラフ辺構築 `radiusgraphEdge(edgeScoreCalculationModule)`

距離閾値 $r_0 > 0$ に基づく有向半径グラフ（厳密不等号 $d_{ij} < r_0$）を生成する：
$$E(t) = \{(i, j) \in V \times V \mid \text{sameBatch}(i, j) \land d_\varepsilon(\mathbf{x}_i(t), \mathbf{x}_j(t)) < r_0 \land (\text{selfLoop} \lor i \neq j)\}$$

- **正則化距離 `norm_dr(dr)`**:
  微分可能性（原点での $\nabla \|\mathbf{r}\|$ 発散回避）のため、$\varepsilon = 10^{-5}$（既定）を用いて成分ごとにクランプする：
  $$\tilde{\Delta r}_k = \begin{cases} \Delta r_k & (|\Delta r_k| > \varepsilon) \\ +\varepsilon & (|\Delta r_k| \le \varepsilon) \end{cases}, \qquad d_\varepsilon(\Delta \mathbf{r}) = \|\tilde{\Delta \mathbf{r}}\|_2 = \sqrt{\sum_{k=1}^d \tilde{\Delta r}_k^2}$$
  - **性質**: $\tilde{\Delta r}_k^2$ は $\Delta r_k \mapsto -\Delta r_k$ に関して偶関数であるため、非周期距離では $d_\varepsilon(\mathbf{x}_i, \mathbf{x}_j) = d_\varepsilon(\mathbf{x}_j, \mathbf{x}_i)$ の対称性が保たれる。ただし $i = j$ のとき $d_\varepsilon(\mathbf{0}) = \sqrt{d}\varepsilon > 0$。
- **非バッチ vs マルチバッチ処理**:
  - `multiBatch = False`: 単一グラフに対し $N \times N$ 距離行列を計算。`selfLoop = False` の場合、`distanceMatrix.fill_diagonal_(r0 + 1)` により対角成分を除外（インプレース変更 [A-07]）。
  - `multiBatch = True`: `bnn`（バッチ毎ノード数）と `selfLoop` をキャッシュし、変化時のみ `sameBatchEdgeCandidateNodePairs_*` を再計算（`judge_reCalc_edgeCands`）。候補ペアのみ距離計算を行うことでバッチ間計算を回避する。

#### 2.4.2 微分可能辺変化スコア (`distanceSigmoid`, `pAndLogit2KLdiv`)

- **`distanceSigmoid(r_scale, selfloop, multiBatch)`**（既定 $r_{\text{scale}} = r_0 / 10$）:
  入力 $\delta = r_0 - d_{ij}$ に対し、ロジット $\ell_{ij} = \frac{r_0 - d_{ij}}{r_{\text{scale}}}$ と存在確率 $p_{ij} = \sigma(\ell_{ij}) = \frac{1}{1 + e^{-\ell_{ij}}}$ のペア $(p_{ij}, \ell_{ij})$ を返す（非バッチ時は上三角 `triu` のみ抽出）。
- **`pAndLogit2KLdiv`**:
  時刻 $t_0$ のスコア $s^{(0)} = (p^{(0)}, \ell^{(0)})$ と時刻 $t_1$ のスコア $s^{(1)} = (p^{(1)}, \ell^{(1)})$ に対し、各サブグラフで以下を計算する：
  $$J(s^{(0)}, s^{(1)}) = \frac{1}{M} \sum_{e=1}^M \big(p_e^{(0)} - p_e^{(1)}\big)\big(\ell_e^{(0)} - \ell_e^{(1)}\big)$$
  - **数理的意味（[定理 T-7](#7-対称性保存則数理的性質)）**: $p = \sigma(\ell)$ より $\ell = \ln\frac{p}{1-p}$ であるため、各項 $(p^{(0)} - p^{(1)})(\ell^{(0)} - \ell^{(1)})$ はベルヌーイ分布間の **対称化 KL ダイバージェンス（Jeffreys 発散）** に厳密一致する：
    $$(p^{(0)} - p^{(1)})(\ell^{(0)} - \ell^{(1)}) = D_{\text{KL}}\big(\text{Bern}(p^{(0)}) \,\|\, \text{Bern}(p^{(1)})\big) + D_{\text{KL}}\big(\text{Bern}(p^{(1)}) \,\|\, \text{Bern}(p^{(0)})\big) \ge 0$$
  - **実装欠陥**: 返り値を `torch.tensor(list(...))` で構築しているため、PyTorch の計算グラフ（`grad_fn`）が切断される（[A-08]）。

---

## 3. ベンチマークモデル1: 調和相互作用モデル (`springPotentialModel*`)

ファイル群:
- `collectiveMotionNN/examples/springPotentialModel.py` (407行)
- `collectiveMotionNN/examples/springPotentialModel_nonParametric2DFullODELearn_optimizers.py` (637行)
- `collectiveMotionNN/examples/springPotentialModel_reSimulate.py` (228行)

### 3.1 状態空間とグラウンドトゥルース物理 SDE (`interactionModule`)

各粒子 $i \in \{1,\dots,N\}$ の状態は位置と速度の組 $\mathbf{z}_i(t) = (\mathbf{x}_i(t), \mathbf{v}_i(t)) \in \mathbb{R}^{2d}$（標準 $d=2$）。

- **バネポテンシャル (`springPotential`)**: パラメータ $c = e^{\log c} > 0$, $r_c = e^{\log r_c} > 0$, 指数 $p$（既定 $p=2$）に対し
  $$U(r) = c (r - r_c)^p, \qquad F(r) = -\frac{dU}{dr} = -c\,p\,(r - r_c)^{p-1}$$
- **運動方程式（2階 Langevin 型 SDE）**:
  $$\begin{aligned}
  d\mathbf{x}_i &= \mathbf{v}_i\,dt \\
  d\mathbf{v}_i &= \left[\sum_{j \in \mathcal{N}_i(t)} F(\|\mathbf{r}_{ij}\|)\,\hat{\mathbf{r}}_{ij} - \gamma \mathbf{v}_i\right] dt + \sigma\,d\mathbf{W}_i(t)
  \end{aligned}$$
  ここで $\mathbf{r}_{ij} = \text{distanceCalc}(\mathbf{x}_i, \mathbf{x}_j) = \mathbf{x}_i - \mathbf{x}_j$（エッジは `src=j -> dst=i`）、$\hat{\mathbf{r}}_{ij} = \mathbf{r}_{ij} / \max(\|\mathbf{r}_{ij}\|, 10^{-12})$、`sigmaMatrix` $= \begin{bmatrix} \mathbf{0}_{d \times d} \\ \sigma I_d \end{bmatrix} \in \mathbb{R}^{2d \times d}$。
  - 符号確認: $r > r_c$ かつ $c, p > 0$ のとき $F(r) < 0$ となり、$\mathbf{r}_{ij} = \mathbf{x}_i - \mathbf{x}_j$ と逆向き（$j$ へ向かう**引力**）が働く。$r < r_c$ のときは**斥力**が働く。

### 3.2 ノンパラメトリック学習モデル階層

| クラス名 | 2体相互作用メッセージ $\mathbf{m}_{j \to i}$ | 1体項（自己加速度） | 構造的対称性 |
|---|---|---|---|
| `interactionModule` (真値) | $-cp(\|\mathbf{r}_{ij}\|-r_c)^{p-1}\hat{\mathbf{r}}_{ij}$ | $-\gamma \mathbf{v}_i$ | $E(d)$ 同変 + 作用反作用 |
| `interactionModule_nonParametric_acceleration` | $f_{\text{NN}}(\|\mathbf{r}_{ij}\|)\,\hat{\mathbf{r}}_{ij}$ ($1 \to 1$) | $-\gamma \mathbf{v}_i$ | $E(d)$ 同変 + 作用反作用 |
| `interactionModule_nonParametric_2Dacceleration` | $\mathbf{f}_{\text{NN}}(\mathbf{r}_{ij})$ ($d \to d$) | $-\gamma \mathbf{v}_i$ | 平行移動不変のみ |
| `interactionModule_nonParametric_2Dfull` *(論文標準)* | $\mathbf{f}_{\text{NN}}(\mathbf{r}_{ij})$ ($d \to d$) | $\mathbf{f}_{2,\text{NN}}(\mathbf{v}_i)$ ($d \to d$) | 平行移動不変のみ |

- **MLP 構造 (`createNNsequence`)**:
  `Linear(N_in, h_1) -> Act -> ... -> Linear(h_L, N_out) [-> scalingLayer(bias_dim)]`
  論文標準: `NNshape = NN2shape = [128, 128, 128]`, `Act = ELU`, `useScaling = True`, `scalingBias = True` (`N_dim=2`), バイアス0初期化, `log_alpha = -20.0`。

### 3.3 データセットと損失関数

- **`myDataset` / `batchedSubset`**:
  軌跡テンソル $X \in \mathbb{R}^{N_t \times N_{\text{batch}} \times N_{\text{particles}} \times 2d}$ から、有効時刻窓数 $T_{\max} = N_t - \text{delayTruth}$ として各サンプル $k \in \{0, \dots, N_{\text{batch}} T_{\max} - 1\}$ を $(b, t) = \text{divmod}(k, T_{\max})$ に対応付け、入力グラフ $G(X[t, b])$ と教師状態 $X[t + \text{delayTruth}, b]$ を返す。`batchedSubset` は**バッチ（軌跡）単位**で train / valid / test を分割し、同一軌跡からの時間リークを防ぐ。
- **損失関数 (`myLoss`, `myLoss_normalized`)**:
  予測状態 $\hat{\mathbf{z}} = (\hat{\mathbf{x}}, \hat{\mathbf{v}})$、真値 $\mathbf{z} = (\mathbf{x}, \mathbf{v})$ に対し:
  $$\mathcal{L}_{xy} = \text{MSE}(\Delta\mathbf{r}(\hat{\mathbf{x}}, \mathbf{x}), \mathbf{0}), \qquad \mathcal{L}_v = \text{MSE}(\hat{\mathbf{v}}, \mathbf{v})$$
  無次元化版 (`nondimensionalLoss=True`) ではそれぞれ真値のゼロ基準二乗ノルム平均で正規化する：
  $$\tilde{\mathcal{L}}_{xy} = \frac{\mathcal{L}_{xy}}{\text{MSE}(\Delta\mathbf{r}(\mathbf{0}, \mathbf{x}), \mathbf{0})}, \qquad \tilde{\mathcal{L}}_v = \frac{\mathcal{L}_v}{\text{MSE}(\mathbf{0}, \mathbf{v})}$$
  総損失: $\mathcal{L} = \tilde{\mathcal{L}}_{xy} + w_v \tilde{\mathcal{L}}_v\ (+ w_s \tilde{\mathcal{L}}_{\text{score}})$。

---

## 4. ベンチマークモデル2: 異種混合集団運動モデル (`multitypedCollectiveMotion*`)

ファイル群:
- `collectiveMotionNN/examples/multitypedCollectiveMotionFunctions.py` (621行)
- `collectiveMotionNN/examples/multitypedCollectiveMotion_utils.py` (260行)
- `collectiveMotionNN/examples/multitypedCollectiveMotion_nonParametricODE2Dsym_clarified.py` (573行)
- `collectiveMotionNN/examples/multitypedCollectiveMotion_reSimulate.py` (231行)

### 4.1 状態空間とグラウンドトゥルース物理 SDE (`interactionModule`)

各粒子 $i \in \{1,\dots,N\}$ は、静的種別ラベル $c_i \in \{0, \dots, C-1\}$（標準 $C=2$）および動的状態 $\mathbf{z}_i(t) = (\mathbf{x}_i(t), \theta_i(t)) \in \mathbb{R}^2 \times \mathbb{R}$（位置2次元＋極性角1次元、計 $2d-1 = 3$ 次元）を持つ。極性単位ベクトルを $\mathbf{p}_i = (\cos\theta_i, \sin\theta_i)^\top$ とする。

エッジ `src=j -> dst=i` に対し、実装では $\mathbf{r}_{ji} = \text{distanceCalc}(\mathbf{x}_j, \mathbf{x}_i) = \mathbf{x}_j - \mathbf{x}_i$（相手粒子方向ベクトル）、$d_{ij} = \|\mathbf{r}_{ji}\|_2$、$\hat{\mathbf{r}}_{ji} = \mathbf{r}_{ji} / d_{ij}$ を定義し、以下の3種の相互作用カーネルを用いる：

1. **接触抑制運動 / 排除体積 (Contact Inhibition of Locomotion, CIL)**:
   $$J_{\text{CIL}}(d) = \frac{r}{d} - 1$$
   （論文設定 $r = r_0 = 1.0$ のため、辺が存在する $0 < d < r_0$ で $J_{\text{CIL}}(d) > 0$）
2. **接触追従 (Contact Following, CF)**:
   $$J_{\text{CF}}(\hat{\mathbf{r}}_{ji}, \mathbf{p}_j) = \frac{1 + \hat{\mathbf{r}}_{ji} \cdot \mathbf{p}_j}{2} \in [0, 1]$$
3. **2次元走化性 (Chemoattractant 2D)**:
   第2種変形ベッセル関数 $K_1$（カットオフ $z_c = \text{cutoff} > 0$ 付き ReLU クリップ）を用いた2次元遮蔽ポアソン Green 関数の動径勾配：
   $$J_{\text{chem}}(d) = \frac{\kappa}{2\pi} \max\big(0,\, K_1(\kappa d) - K_1(z_c)\big)$$
   カスタム自動微分 `torch_knFunction` の導関数公式:
   $$\frac{d K_0(z)}{dz} = -K_1(z), \qquad \frac{d K_n(z)}{dz} = -\frac{K_{n-1}(z) + K_{n+1}(z)}{2} \quad (n \ge 1)$$

**運動方程式（過減衰アクティブブラウン粒子 SDE）**:
外積の $z$ 成分を $(\mathbf{p}_i \times \hat{\mathbf{r}}_{ji})_z = p_{i,x}\hat{r}_{ji,y} - p_{i,y}\hat{r}_{ji,x} = \sin(\arg(\mathbf{r}_{ji}) - \theta_i)$ とおくと：
$$\begin{aligned}
d\mathbf{x}_i &= \left[u_0 \mathbf{p}_i - \beta \sum_{j \in \mathcal{N}_i(t)} J_{\text{CIL}}(d_{ij})\,\hat{\mathbf{r}}_{ji}\right] dt \\
d\theta_i &= \left[A_{\text{ext}} \cos\theta_i + \sum_{j \in \mathcal{N}_i(t)} \Big(A_{\text{CF}}(c_i) J_{\text{CF}}(\hat{\mathbf{r}}_{ji}, \mathbf{p}_j) - A_{\text{CIL}} J_{\text{CIL}}(d_{ij}) + A_{\text{chem}}(c_i) J_{\text{chem}}(d_{ij})\Big) (\mathbf{p}_i \times \hat{\mathbf{r}}_{ji})_z\right] dt + \sigma\,dW_i(t)
\end{aligned}$$
- 拡散行列: `sigmaMatrix` $= \begin{bmatrix} \mathbf{0}_{d \times (d-1)} \\ \sigma I_{d-1} \end{bmatrix} \in \mathbb{R}^{(2d-1) \times (d-1)}$（$d=2$ で $(3,1)$、角度成分のみ雑音印加）。
- 論文設定: $sde\_type = \text{'stratonovich'}$, $method\_SDE = \text{'heun'}$, $\sigma = \sqrt{0.2}$, $A_{\text{CIL}} = 0$, $A_{\text{ext}} = 0$, $A_{\text{CF}} = [0.1, 0.9]$, $A_{\text{chem}} = [2.0, 0.2]$, $\beta = 1.0$, $u_0 = 1.0$, $\kappa = 0.5$, $\text{cutoff} = 3.5$, $r = r_0 = 1.0$, $L = \text{periodic} = 20$。

### 4.2 $SE(2)$-同変ノンパラメトリックモデル (`interactionModule_nonParametric_2Dsym`)

論文の中核アーキテクチャ。4つの MLP ($f_1, f_2, f_3, f_4$) と種別埋め込み層 (`nn.Embedding(C, N_emb)`, `seperate_embed=True` 時は4個独立、False時は1個共有) から構成される。

回転行列を $R(\phi) = \begin{pmatrix}\cos\phi & -\sin\phi \\ \sin\phi & \cos\phi\end{pmatrix}$ とする（`rot_tensor(v, phi)`）。

1. **ボディ固定座標系への不変特徴抽出 (`calc_message`, edge $j \to i$)**:
   $$\tilde{\mathbf{r}}_{ij} = R(-\theta_i)\,\Delta\mathbf{r}_{\text{MIC}}(\mathbf{x}_i, \mathbf{x}_j) \in \mathbb{R}^2$$
   $$\Delta\theta_{ji} = (\theta_j - \theta_i) \bmod 2\pi \in [0, 2\pi)$$
   - 注意: 真値 `interactionModule` は $\mathbf{x}_j - \mathbf{x}_i$ を使うのに対し、`2Dsym` は $\mathbf{x}_i - \mathbf{x}_j$ を用いる（符号規約が逆だが NN が吸収）。
2. **2体相互作用メッセージ**:
   $$\mathbf{m}_{j \to i}^{v,\text{body}} = \mathbf{f}_1\big(\tilde{\mathbf{r}}_{ij},\, \Delta\theta_{ji},\, \mathbf{e}_1(c_i),\, \mathbf{e}_1(c_j)\big) \in \mathbb{R}^2$$
   $$m_{j \to i}^{\theta} = f_2\big(\tilde{\mathbf{r}}_{ij},\, \Delta\theta_{ji},\, \mathbf{e}_2(c_i),\, \mathbf{e}_2(c_j)\big) \in \mathbb{R}$$
   入力次元: $(2d - 1) + 2 N_{\text{emb}}$（$d=2, N_{\text{emb}}=2$ で 7次元）。
3. **集約とグローバル座標系への逆回転 (`f`)**:
   $$\frac{d\mathbf{x}_i}{dt} = R(\theta_i \bmod 2\pi)\left(\sum_{j \in \mathcal{N}_i} \mathbf{m}_{j \to i}^{v,\text{body}} + \mathbf{f}_3\big(\mathbf{e}_3(c_i)\big)\right)$$
   $$\frac{d\theta_i}{dt} = \sum_{j \in \mathcal{N}_i} m_{j \to i}^{\theta} + f_4\big(\mathbf{e}_4(c_i)\big)$$
   - `f3NN`, `f4NN` の入力次元は $N_{\text{emb}}$（位置・角度非依存のボディ固定自己推進速度・自己カイラルトルク）。
   - この構成により、任意の並進 $\mathbf{a} \in \mathbb{R}^2$・任意回転 $\alpha \in \mathbb{R}$ に対し**厳密な $SE(2)$ 同変性**が構造的に保証される（[定理 T-1](#7-対称性保存則数理的性質)）。

### 4.3 角度損失 (`thetaLoss`) およびデータセット拡張 (`myDataset_classify`)

- **`thetaLoss`**:
  $$\mathcal{L}_\theta(\hat{\theta}, \theta) = 1 - \frac{1}{M}\sum_{k=1}^M \cos(\hat{\theta}_k - \theta_k) \in [0, 2]$$
  $2\pi$ 周期性を持ち、$\hat{\theta}_k \equiv \theta_k \pmod{2\pi}$ のときのみ $0$ となる。小誤差極限では $\frac{1}{2}\text{MSE}(\hat{\theta}, \theta)$ に一致。
- **`myDataset_classify`**:
  `hideCelltype=True` 時に各粒子に固有ID `0..N_particles-1` を擬似 `celltype` として割り当て、教師なし種別分類（各粒子ごとの埋め込み学習）を可能にする拡張データセット。

---

## 5. 学習・再シミュレーション・評価パイプライン仕様

### 5.1 論文再現用正規パラメータ表

| パラメータ | Harmonic Interaction Model (`harmonic_interaction_model.ipynb`) | Mixed-Species Model (`mixed_species_model.ipynb`) |
|---|---|---|
| 空間次元 $d$ / 粒子数 $N$ | $d=2$, $N=100$ | $d=2$, $N=400$ (`ratio_celltypes=[0.5, 0.5]`) |
| 領域 $L$ / 周期境界 | $L=5$, `periodic=None` | $L=20$, `periodic=20` |
| 相互作用半径 $r_0$ / 自己ループ | $r_0=5.0$, `selfloop=False` | $r_0=1.0$, `selfloop=False` |
| 軌跡数 $N_{\text{batch}}$ / valid比 / seed | $6$ / $0.5$ (3 train, 3 valid) / `42` | $6$ / $0.5$ (3 train, 3 valid) / `42` |
| シミュレーション時間 $t_{\max}, \Delta t_{\text{step}}, \Delta t_{\text{save}}$ | $50.0,\ 0.1,\ 1.0$ ($N_t = 51$) | $300.0,\ 0.1,\ 1.0$ ($N_t = 301$) |
| SDE 解法 / タイプ / 雑音 $\sigma$ | `euler` / `ito` / `0.001` | `heun` / `stratonovich` / $\sqrt{0.2}$ |
| 学習予測窓 `delayPredict` ($\tau$) / `dt_train` | `10` ($\tau=10.0$) / `0.1` | `1` ($\tau=1.0$) / `0.1` |
| Neural ODE 解法 / 最適化器 | `euler` / `Lamb(lr=1e-3, betas=(0.5, 0.4))` | `euler` / `Lamb(lr=1e-3, betas=(0.5, 0.4))` |
| エポック数 / ミニバッチ / 辺更新バッチ | `6000` / `60` / `60` | `20000` / `60` / `60` *(実装では1に固定 [A-10])* |
| NN構成 / 活性化 / ScalingLayer | `[128]*3` ×2 / `ELU` / `True (bias=True)` | `[128]*3` ×4 / `ELU` / `True (bias=True)`, `seperate_embed=True` |
| 重み・バイアス・Scaling 初期化 | weight=既定, bias=`zeros_`, `log_alpha=-20.0` | weight=既定, bias=`zeros_`, `log_alpha=-20.0` |
| 損失関数 | `myLoss_normalized` (`useScore=False`) | `myLoss_normalized` (`useScore=False`) |

### 5.2 学習ループ状態遷移仕様

1. **エポック開始**: `train()` モード切替、学習率記録、`flg_zerograd = True`。
2. **ミニバッチ反復 (`i_minibatch = 1..M`)**:
   - `flg_zerograd` が真なら `optimizer.zero_grad()`。
   - `loadGraph(graph)` → `NeuralODE` で $t \in [0, \tau]$ を `dt_train` 刻みで積分し $x_{\text{pred}}(\tau)$ を取得。
   - 損失計算 → `loss.backward(create_graph=highOrderGrad)`。
   - `i_minibatch % N_train_minibatch_integrated == 0` なら `optimizer.step()`, `flg_zerograd = True`；さもなくば `flg_zerograd = False`。
3. **端数勾配フラッシュ**: ループ終了後、`i_minibatch % N_train_minibatch_integrated > 0` なら `optimizer.step()`。スケジューラ有効時は `scheduler.step()`。
4. **検証とチェックポイント保存**:
   - `eval()` + `torch.no_grad()` で全検証ミニバッチの**バッチサイズ重み付き平均損失**を算出。
   - `valid_loss < best_valid_loss` ならば、`deleteGraph()` でグラフを解放後 `cloudpickle.dump(model.to('cpu'))` で最良モデルを保存し、GPUへ戻して `best_valid_loss` を更新。
   - 毎エポック、損失履歴・実行時間・学習率履歴をディスクに保存。

### 5.3 評価メトリクス (`*_calcError.ipynb`)

データセット全時刻・全バッチの粒子対（辺）および粒子（ノード）上で真の相互作用関数と学習済 NN 出力を比較する：
$$\text{nMSE}(F_{\text{true}}, F_{\text{pred}}) = \frac{\frac{1}{K}\sum_{k=1}^K \|F_{\text{pred},k} - F_{\text{true},k}\|_2^2}{\frac{1}{K}\sum_{k=1}^K \|F_{\text{true},k}\|_2^2}, \qquad \text{nMAE}(F_{\text{true}}, F_{\text{pred}}) = \frac{\text{mean}(|F_{\text{pred}} - F_{\text{true}}|)}{\text{mean}(|F_{\text{true}}|)}$$
（異種混合モデルで真値が恒等0の $g_1$ ($A_{\text{ext}}=0$) に対しては非正規化 MSE / MAE を使用）。

---

## 6. データ形式・テンソル形状不変条件・I/O 契約

| ファイル種別 | モデル1 (Harmonic) | モデル2 (Mixed-Species) | 形状 / スキーマ |
|---|---|---|---|
| 軌跡データ (`save_x_SDE`) | `Spring_SDE_traj.pt` | `Mcm_SDE_traj_celltype.pt` | モデル1: `Tensor[N_t, N_batch, N_particles, 2*N_dim]`<br/>モデル2: `{'xtheta': Tensor[N_t, N_batch, N_particles, 2*N_dim-1], 'celltype': LongTensor[N_batch, N_particles]}` |
| 時刻配列 (`save_t_SDE`) | `Spring_SDE_t_eval.pt` | `Mcm_SDE_t_eval.pt` | `Tensor[N_t]`, `arange(0, t_max+dt_step, dt_save)` |
| モデルファイル | `*.pt` (`cloudpickle`) | `*.pt` (`cloudpickle`) | CPU上の `dynamicGSDEwrapper` (`graph is None`) |
| 損失履歴 | `*_loss_history.pt`, `*_validloss_history.pt` | 同左 (+ `.txt`) | `Tensor[N_steps, 3]` (列: `[xy, v or theta, score]`, 非検証ステップは `NaN`) |
| パラメータ記録 | `*_parameters.npy` / `.txt` | 同左 | `main()` 引数辞書 |
| 粒子種別配分不変条件 | — | `N_particles_ct` | $\sum_{c=0}^{C-1} N_{\text{particles},c} = N_{\text{particles}}$（最終種別で丸め誤差吸収） |

---

## 7. 対称性・保存則・数理的性質

以下はすべて `formal/verify/verify_symbolic_proofs.py` により **SymPy で機械的に記号証明済み** である（詳細は `docs/FORMAL_METHODS_REPORT.md` 参照）：

| 定理ID | 対象 | 数学的主張 | 証明結果 |
|---|---|---|---|
| **T-1** | `2Dsym` (`multityped`) | 任意の並進 $\mathbf{a}\in\mathbb{R}^2$、回転 $\alpha\in\mathbb{R}$ に対し、$\tilde{\mathbf{r}}_{ij}, \Delta\theta_{ji}$ は $SE(2)$-不変、$\dot{\mathbf{x}}_i$ は $SE(2)$-同変（$\dot{\mathbf{x}}_i' = R(\alpha)\dot{\mathbf{x}}_i$）、$\dot{\theta}_i$ は $SE(2)$-不変。 | **証明済** |
| **T-2** | `multityped.interactionModule` | $A_{\text{ext}} = 0$ のとき真値モデルも厳密に $SE(2)$-同変。$A_{\text{ext}} \neq 0$ のときは $\cos(\theta_i+\alpha) \neq \cos\theta_i$ により $SO(2)$ 対称性が破れる。 | **証明済** |
| **T-3** | `springPotentialModel` | 非周期空間で $E(d)$-同変性および作用反作用の法則 $\mathbf{F}_{ij} + \mathbf{F}_{ji} = \mathbf{0}$ が厳密成立。 | **証明済** |
| **T-4** | `springPotentialModel` | 一定辺集合・無雑音 ($\sigma=0$) 下で、全エネルギー $H = \frac{1}{2}\sum_i \|\mathbf{v}_i\|^2 + \frac{1}{2}\sum_{(i,j)\in E} U(r_{ij})$ の時間微分は $\dot{H} = -\gamma \sum_i \|\mathbf{v}_i\|^2 \le 0$（$\gamma=0$ で厳密保存）。全運動量 $\mathbf{P} = \sum_i \mathbf{v}_i$ は $\dot{\mathbf{P}} = -\gamma \mathbf{P}$ に従う。 | **証明済** |
| **T-5** | `torch_knFunction` / `J_chemoattractant2D` | $K_0'(z)=-K_1(z)$、$K_n'(z)=-\frac{1}{2}(K_{n-1}(z)+K_{n+1}(z))$ が恒等成立。さらに $-\frac{d}{dr}\big[\frac{1}{2\pi}K_0(\kappa r)\big] = \frac{\kappa}{2\pi}K_1(\kappa r)$。 | **証明済** |
| **T-6** | `J_CF`, `J_CIL`, `thetaLoss` | $J_{\text{CF}} \in [0, 1]$、$J_{\text{CIL}}(d) \ge 0 \iff 0 < d \le r$、$\mathcal{L}_\theta \in [0, 2]$ かつ $2\pi$-周期・$\frac{1}{2}(\Delta\theta)^2 + O(\Delta\theta^4)$。 | **証明済** |
| **T-7** | `distanceSigmoid` + `pAndLogit2KLdiv` | $(p_0 - p_1)(\ell_0 - \ell_1) = D_{\text{KL}}(\text{Bern}(p_0)\|\text{Bern}(p_1)) + D_{\text{KL}}(\text{Bern}(p_1)\|\text{Bern}(p_0)) \ge 0$（等号 $\iff p_0=p_1$）。 | **証明済** |
| **T-8** | `euclidDistance_periodic` / `norm_dr` | 最小像は $(-L/2, L/2]^d$ に収まり、カットローカス $\Delta x = \pm L/2$ で反交換律が破れる。`norm_dr` の $\varepsilon$ クランプは距離の対称性を保持する。 | **証明済** |
| **T-9** | `graph_utils` / `myDataset` | `multiVariableNdataInOut` の可逆性、`calc_t_batch` の全単射性、`t + delayTruth < N_t` 境界安全性。 | **証明済** |

---

## 8. 現行実装の欠陥・仕様乖離監査 (Implementation Audit)

形式仕様化の過程で、ソースコード精読および静的/モデル検査により**16件の明確な実装欠陥・仕様乖離**を特定した（全件を `formal/verify/` で機械的に再現・検証済み）：

| ID | 重大度 | 該当箇所 | 欠陥・乖離の内容 |
|---|---|---|---|
| **A-01** | Medium | `utils.py:30-32` | `euclidDistance_periodic.periodicLength` が `register_buffer` されていないため `.to(device)` で GPU へ移動せずデバイス不一致リスクがある。 |
| **A-02** | High | `utils.py:101-105` | `flattenInList(None, sample)` が未初期化メモリを含む `torch.empty([1], ...)` を返す（`loss_grad_norm` に不定値混入）。 |
| **A-03** | High | `utils.py:151-155` | `main_parser.make()` が戻り値 `None` の `self.add_argument(...)` を `parser` に再代入するため2個目の引数追加で `AttributeError` で必ずクラッシュする。 |
| **A-04** | Medium | `graph_utils.py:179-183` | `edgeRefresh.createEdge` が `self.loadGraph(gr)` を `update_adjacency` の**前**に呼ぶため、`dgl.batch(gs)` で新グラフが返された際 `self.graph` が辺更新前の旧グラフを参照し続ける。 |
| **A-05** | High | `wrapper_modules.py:88-89` vs `graph_utils.py:179` | `dynamicGNDEmodule.edgeInitialize` が `createEdge(gr, args)` と位置引数で呼ぶため、`args` が第2引数 `score` に誤束縛される（`args` 非 `None` 時に破壊的）。 |
| **A-06** | Medium | `wrapper_modules.py:110` vs `sample_modules.py:203-205` | `edgeScoreCalculationModule.__init__` の `multiBatch` 既定値が `1`（truthy）である一方、`radiusgraphEdge` は `False`（falsy）。また `reset_N_multiBatch` が `scoreCalcModule.def_selfloop_batch(multiBatch=...)` を更新しないため、実行時切替で `distanceSigmoid` のバッチモードが不整合になる。 |
| **A-07** | Low | `sample_modules.py:23, 212-214` | `radiusGraphEdge_noSelfLoop` が `distanceMatrix.fill_diagonal_(r0+1)` で入力をインプレース破壊する。`forward_score` では後続の `scoreCalcModule(r0 - out[0])` にも波及する（`triu(diagonal=1)` で偶発的にマスクされているが `selfLoop` 切替・カスタムスコア器で顕在化）。 |
| **A-08** | High | `sample_modules.py:219-223` | `pAndLogit2KLdiv.forward` が `torch.tensor(list(...))` で新テンソルを生成するため `autograd` 計算グラフが切断され、`useScore=True` 時にスコア損失から微分が伝播しない。 |
| **A-09** | High | `springPotentialModel_nonParametric2DFullODELearn_optimizers.py:68,94` & `multitypedCollectiveMotion_nonParametricODE2Dsym_clarified.py:69,102` | 両スクリプトの `main_parser()` で `--bm_levy` が二重登録されており、CLI から起動すると `argparse.ArgumentError` で即座に失敗する。 |
| **A-10** | High | `multitypedCollectiveMotion_nonParametricODE2Dsym_clarified.py:365,399` | `edgeModule` は `multiBatch = N_batch_edgeUpdate > 1` で初期化されるのに、`init_SDEwrappers` 呼び出しで `N_batch_edgeUpdate=1` がハードコードされており、論文設定 (`N_batch_edgeUpdate=60`) で `edgeRefresh`（単一分割）と `edgeModule`（マルチバッチモード）のモード不整合が発生する。 |
| **A-11** | Critical | `multitypedCollectiveMotion_utils.py:87,254` | `run_ODEsimulate` 内で計算したローカル変数 `score_truth` が返却されず、`calcLoss` が未定義グローバル `score_truth` を参照するため `useScore=True` で必ず `NameError` が発生する。 |
| **A-12** | Critical | `multitypedCollectiveMotion_reSimulate.py:188` vs `multitypedCollectiveMotionFunctions.py:190` | `isSDE=True` の再シミュレーションで `BrownianInterval` のサイズを `(N, N_dim)`（2次元）で生成しているが、`sigmaMatrix` は `(2*N_dim-1, N_dim-1)`（1次元雑音）であるため `torchsde` で次元不一致エラーが発生する。 |
| **A-13** | Medium | `springPotentialModel_reSimulate.py:163-164` & `multitypedCollectiveMotion_reSimulate.py:165-166` | 再シミュレーション時に `periodic` 引数を `calc_module.periodic` には反映するが、`edgeRefresher.edgeConditionModule.periodicLength` を更新しないため、学習時と異なる境界条件を指定すると辺構築と力計算で境界条件が食い違う。 |
| **A-14** | Medium | `multitypedCollectiveMotion_utils.py:223-226` | `makeGraphDataLoader` が仮引数 `drop_last`, `shuffle`, `pin_memory` を無視し、`drop_last=False, shuffle=True, pin_memory=True` をハードコードしている（`valid_loader` / `test_loader` も常にシャッフルされる）。 |
| **A-15** | High | `harmonic_interaction_model_calcError.ipynb` Cell 15 & `mixed_species_model_calcError.ipynb` Cell 21 | `gs = [dgl.graph(...)] * len(ns)` により全要素が同一 `DGLGraph` オブジェクトを参照（Pythonリスト乗算エイリアシング）。`N_minibatch > 1` かつ `len(ns) > 1` のとき全バッチが最終バッチ `ns[-1]` のデータで上書きされ、`calcError` が最後のバッチのみを重複評価する重大バグ。 |
| **A-16** | Medium | `springPotentialModel_nonParametric2DFullODELearn_optimizers.py:511-513,565-567` & `multitypedCollectiveMotion_utils.py:248-250` | `useScore=True` かつ `len(score()) == 0` のフォールバック分岐で `reset_forceUpdateMode(True)` を設定したまま `False` に戻さない（スティッキー状態遷移）。 |

---

## 9. 形式手法アーティファクトとの対応表

| 仕様領域 | 形式手法 | ファイル | 検証内容 |
|---|---|---|---|
| 動的辺更新・キャッシュ・スコアプロトコル | **TLA+** + 網羅モデル検査 | `formal/tla/EdgeRefreshProtocol.tla` | 安全不変条件（ノード数保存・バッチ分離・時刻単調性・モード整合性）および欠陥 A-04/A-05/A-06/A-10/A-16 の反例トレース生成 |
| 学習・勾配累積・検証・保存パイプライン | **TLA+** + 網羅モデル検査 | `formal/tla/TrainingPipeline.tla` | train/valid/test 非交差性、勾配累積フラッシュ完全性、最良検証損失単調性、保存時グラフ解放保証 |
| バッチ化グラフ・辺候補・データセット構造 | **Alloy** + 有界関係検査 | `formal/alloy/CollectiveMotionGraph.als` | クロスバッチ辺非存在、自己ループ制御、マルチバッチ厳密分割、半径グラフ対称性、データセット分割非交差性 |
| 周期境界・添字全単射・粒子数保存 | **SMT-LIB2** | `formal/smt/periodic_and_indexing.smt2` | 最小像規則の値域・最適性、カットローカス非対称性反証、`edge2batchNumEdges` 境界安全性、`calc_t_batch` 全単射 |
| 物理法則・対称性・微分公式・発散恒等式 | **SymPy 記号証明** + 数値検証 | `formal/verify/verify_symbolic_proofs.py` | 定理 T-1〜T-9 の厳密記号証明および Bessel/RK4 数値検証 |
| リポジトリ実装の静的照合 | **Python AST 監査** | `formal/verify/verify_relational_and_ast.py` | 欠陥 A-01〜A-16 のソースコード上の存在を自動検証 |
