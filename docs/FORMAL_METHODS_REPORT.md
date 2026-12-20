# `collectiveMotionNN` 形式手法適用・検証レポート

> **対象**: `collectiveMotionNN` リポジトリ全体（仕様書: `docs/SPECIFICATION.md`）
> **適用手法**: TLA+（状態遷移モデル検査）、Alloy 6（関係・構造モデル検査）、SMT-LIB2（数値・添字検証条件）、SymPy（記号定理証明）、静的 AST 監査
> **実行検証環境**: Python 3.11.7 (`sympy 1.12`, `scipy 1.11.4`, `numpy 1.26.2`) — `formal/verify/run_all_verifications.py`

---

## 1. 検証エグゼクティブサマリ

| 検証カテゴリ | 形式仕様ファイル | 実行検証エンジン | 検証規模・結果 |
|---|---|---|---|
| **記号・解析的定理証明** | `formal/verify/verify_symbolic_proofs.py` | SymPy 1.12 + SciPy/NumPy | **9 / 9 定理 厳密証明済**（数値交差検証誤差 $\le 3.04 \times 10^{-10}$） |
| **状態遷移モデル検査 (理想仕様)** | `formal/tla/EdgeRefreshProtocol.tla` (`SPEC`)<br/>`formal/tla/TrainingPipeline.tla` (`SPEC`) | `formal/verify/verify_state_machines.py` (BFS網羅探索) | `EdgeRefreshProtocol`: **376 状態 / 4,824 遷移**, **8/8 不変条件成立**<br/>`TrainingPipeline`: **290 状態 / 295 遷移**, **6/6 不変条件成立** |
| **状態遷移モデル検査 (実装監査)** | `formal/tla/EdgeRefreshProtocol.tla` (`IMPL`) | `formal/verify/verify_state_machines.py` (BFS網羅探索) | **1,230 状態 / 15,760 遷移** を探索し、**4種の不変条件違反に対する最小反例トレースを自動生成** |
| **構造・関係モデル検査** | `formal/alloy/CollectiveMotionGraph.als` | `formal/verify/verify_relational_and_ast.py` (有界網羅検査) | バッチグラフ **388 構成** (A1〜A5) + 軌跡分割 **191 構成** (A6) で **反例 0** |
| **SMT-LIB2 検証条件** | `formal/smt/periodic_and_indexing.smt2` | SMT-LIB v2.6 (`QF_LRA`/`QF_LIA`/`QF_NRA`/`QF_NIA`) + SymPy/NumPy 交差確認 | **6 検証条件 (VC-1〜VC-6)** 記述完了（カットローカス非対称性のSAT証人含む） |
| **実装 AST・ノートブック監査** | `collectiveMotionNN/**/*.py`, `notebooks/*.ipynb` | `formal/verify/verify_relational_and_ast.py` | 仕様書で指摘した **16 / 16 件の実装欠陥 (A-01〜A-16) を自動確認** |

---

## 2. 記号・解析的定理証明の結果 (`verify_symbolic_proofs.py`)

全 9 定理が `SymPy` による厳密な記号操作（差が恒等的に `0` であることの証明）および数値交差検証で機械的に証明された。

| 定理 | 対象モジュール | 証明された数学的性質 | 機械検証ログ |
|---|---|---|---|
| **T-1** | `multitypedCollectiveMotionFunctions.py`<br/>(`interactionModule_nonParametric_2Dsym`) | 任意の並進 $\mathbf{a}\in\mathbb{R}^2$、任意回転 $\alpha\in\mathbb{R}$ に対し、ボディ座標変位 $\tilde{\mathbf{r}}_{ij} = R(-\theta_i)(\mathbf{x}_i - \mathbf{x}_j)$ と相対角 $\Delta\theta_{ji}$ は厳密不変、速度出力 $\dot{\mathbf{x}}_i' = R(\alpha)\dot{\mathbf{x}}_i$ は厳密 $SE(2)$-同変、角速度 $\dot{\theta}_i' = \dot{\theta}_i$ は厳密不変。 | 記号差 `0`<br/>数値誤差 $\max\|\Delta \tilde{\mathbf{r}}\| = 3.82 \times 10^{-15}$, $\max\|\Delta \mathbf{v}\| = 1.69 \times 10^{-15}$ |
| **T-2** | `multitypedCollectiveMotionFunctions.py`<br/>(`interactionModule`) | 真値モデルも $A_{\text{ext}} = 0$ のとき厳密 $SE(2)$-同変（$J_{\text{CF}}$, $(\mathbf{p}_i \times \hat{\mathbf{r}}_{ji})_z$ が不変）。$A_{\text{ext}} \neq 0$ では $\Delta \dot{\theta}_i = A_{\text{ext}}(\cos(\theta_i+\alpha) - \cos\theta_i)$ となり、$\theta_i=0, \alpha=\pi/2$ で $-A_{\text{ext}} \neq 0$ により $SO(2)$ 対称性が破れる。 | 記号差 `0` ($A_{\text{ext}}=0$)<br/>対称性破れ証人 `-A_ext` |
| **T-3** | `springPotentialModel.py`<br/>(`interactionModule`) | 任意の直交変換 $Q \in O(2)$（回転・鏡映）と並進 $\mathbf{a}$ に対し $E(2)$-同変、かつ作用反作用 $\mathbf{F}_{ij} + \mathbf{F}_{ji} = \mathbf{0}$ が恒等成立。 | 記号差 `0` ($SO(2)$・鏡映・作用反作用) |
| **T-4** | `springPotentialModel.py`<br/>(`interactionModule`) | 固定辺集合・無雑音 ($\sigma=0$) 下で $H = \frac{1}{2}\sum_i\|\mathbf{v}_i\|^2 + \frac{1}{2}\sum_{(i,j)\in E}c(r_{ij}-r_c)^p$ の時間微分が $\dot{H} = -\gamma\sum_i\|\mathbf{v}_i\|^2 \le 0$（$\gamma=0$ で厳密保存）、全運動量 $\mathbf{P}=\sum_i\mathbf{v}_i$ が $\dot{\mathbf{P}} = -\gamma\mathbf{P}$ に従う。 | 記号差 `0`<br/>5粒子RK4 ($\gamma=0$) 相対エネルギー誤差 $9.91 \times 10^{-13}$、$\gamma=0.1$ で単調減少確認 |
| **T-5** | `multitypedCollectiveMotionFunctions.py`<br/>(`torch_knFunction`, `J_chemoattractant2D`) | $K_0'(z) = -K_1(z)$, $K_n'(z) = -\frac{1}{2}(K_{n-1}(z)+K_{n+1}(z))$ ($n=1..4$)、および2次元遮蔽ポアソン Green 関数 $G(r)=\frac{1}{2\pi}K_0(\kappa r)$ に対し $-\frac{dG}{dr} = \frac{\kappa}{2\pi}K_1(\kappa r)$。 | 記号差 `0`<br/>SciPy 中心差分との最大相対誤差 $3.04 \times 10^{-10}$ |
| **T-6** | `J_CF`, `J_CIL`, `thetaLoss` | $J_{\text{CF}} \in [0, 1]$（単調増加）、$J_{\text{CIL}}(r)=0$ かつ $dJ_{\text{CIL}}/dd = -r/d^2 < 0$、$\mathcal{L}_\theta(\Delta\theta) = 1-\cos\Delta\theta = 2\sin^2(\Delta\theta/2) = \frac{1}{2}\Delta\theta^2 - \frac{1}{24}\Delta\theta^4 + O(\Delta\theta^6)$（$2\pi$-周期）。 | 記号恒等式すべて成立 |
| **T-7** | `sample_modules.py`<br/>(`distanceSigmoid`, `pAndLogit2KLdiv`) | $p_k = \sigma(\ell_k)$ に対し $(p_0 - p_1)(\ell_0 - \ell_1) \equiv D_{\text{KL}}(\text{Bern}(p_0)\|\text{Bern}(p_1)) + D_{\text{KL}}(\text{Bern}(p_1)\|\text{Bern}(p_0)) \ge 0$（Jeffreys 発散）。 | 記号差 `0`<br/>直接 KL 計算との最大誤差 $1.60 \times 10^{-14}$ |
| **T-8** | `utils.py` (`euclidDistance_periodic`)<br/>`sample_modules.py` (`norm_dr`) | 最小像規則の値域は $(-L/2, L/2]^d$ で周期不変だが、カットローカス $x_1 - x_2 = L/2$ では $\Delta r_{12} = \Delta r_{21} = +L/2$ となり反交換律が破れる。`norm_dr` の $\varepsilon$-クランプは2乗時に偶関数性を保つ。 | 証人 $d_{12}=d_{21}=10.0$ ($L=20$)、`norm_dr^2` 誤差 `0.0` |
| **T-9** | `graph_utils.py`, `myDataset`, `scalingLayer` | `multiVariableNdataInOut` の可逆性、`edge2batchNumEdges` のバッチID完全復元、`calc_t_batch` の全単射と $t+\text{delayTruth} < N_t$ 境界安全性、`scalingLayer` の初期正値スケール $\alpha_0 = e^{-20} \approx 2.061 \times 10^{-9}$。 | 全離散不変条件成立 |

---

## 3. TLA+ 状態遷移モデル検査の結果 (`formal/tla/`)

### 3.1 `EdgeRefreshProtocol.tla`（動的グラフ辺更新プロトコル）

#### (A) 理想仕様モード (`AuditMode = "SPEC"`, `MaxTime = 3`)
- **探索規模**: 到達可能状態数 **376**、評価遷移数 **4,824**
- **検証済み安全不変条件 (8/8 成立・反例 0)**:
  1. `Inv_WrapperEdgesFresh`: `READY` 状態では常にラッパ保持グラフの辺が最新状態に整合
  2. `Inv_CachedEdgesFresh`: `edgeRefresh` 内部キャッシュグラフの辺も最新状態に整合
  3. `Inv_ScoreNeverCorrupted`: `args` による `score` フィールド破壊が発生しない
  4. `Inv_MultiBatchConsistency`: `edgeRefresh.N_multiBatch > 1` $\iff$ `edgeConditionModule.multiBatch` $\iff$ `scoreCalcModule.multiBatch`
  5. `Inv_ReturnScoreConsistency`: `edgeRefresh.returnScore` $\iff$ `edgeConditionModule.returnScore`
  6. `Inv_ScoreMonotonicity`: `lastScoreTime <= lastSolverTime` かつ `processedScoreLen <= lastScoreTime + 1`
  7. `Inv_NoStickyForceUpdate`: スコア空フォールバック後に `forceUpdate` が恒久的に `True` 固定にならない
  8. `Inv_CleanAfterDelete`: `deleteGraph()` 後にグラフ・スコア・タイムスタンプが完全に初期化される

#### (B) 現行実装監査モード (`AuditMode = "IMPL"`, `MaxTime = 2`)
- **探索規模**: 到達可能状態数 **1,230**、評価遷移数 **15,760**
- **自動生成された最小反例トレース (4件)**:

| 違反した安全不変条件 | 対応欠陥ID | 最小反例長 | 最短反例トレース |
|---|---|---|---|
| `Inv_MultiBatchConsistency` | **A-10** (および **A-06**) | 0 ステップ | `Init` （`init_SDEwrappers` が `N_batch_edgeUpdate=1` をハードコードするため初期状態で既に不整合） |
| `Inv_CachedEdgesFresh` | **A-04** | 1 ステップ | `Init -> LoadGraph(x=1, hasArgs=False)` （`createEdge` が `update_adjacency` 前に旧グラフを `self.graph` に格納） |
| `Inv_ScoreNeverCorrupted` | **A-05** | 1 ステップ | `Init -> LoadGraph(x=1, hasArgs=True)` （`edgeInitialize` が `createEdge(gr, args)` を位置引数呼び出しし `score` に `args` が束縛） |
| `Inv_NoStickyForceUpdate` | **A-16** | 2 ステップ | `Init -> LoadGraph(x=1, hasArgs=False) -> ScoreFallbackForceUpdate` （フォールバックで `forceUpdate=True` のまま復帰しない） |

### 3.2 `TrainingPipeline.tla`（学習・勾配累積・検証・保存パイプライン）

- **パラメータ**: `NBatch=4, NValid=2, NTest=0, NumMinibatches=5, AccumSteps=2, MaxEpochs=2, LossDomain={1,2,3}`（端数ミニバッチ $5 \bmod 2 = 1$ を含む構成）
- **探索規模**: 到達可能状態数 **290**、評価遷移数 **295**
- **検証済み安全不変条件 (6/6 成立・反例 0)**:
  1. `Inv_NoDataLeakage`: train / valid / test 軌跡集合の厳密非交差性と全体被覆
  2. `Inv_NoLostGradients`: 検証・保存・終了時点での未適用勾配数が常に `0`（端数フラッシュの完全性）
  3. `Inv_AccumBounds`: 累積勾配数が常に `AccumSteps` 以下
  4. `Inv_CheckpointSavedAfterFirstEpoch`: 第1エポック完了以降は必ず有限の最良検証損失とチェックポイントが存在
  5. `Inv_CheckpointGraphClean`: シリアライズ済みチェックポイントには常に `deleteGraph()` 済みのクリーンな状態が保存
  6. `Inv_SchedulerExact`: 学習率スケジューラのステップ回数が完了エポック数と厳密一致

---

## 4. Alloy 構造・関係モデル検査の結果 (`formal/alloy/CollectiveMotionGraph.als`)

| アサーション | 検証対象 | 有界探索結果 |
|---|---|---|
| **A1** `NoCrossBatchEdges` | `sameBatchEdgeCandidateNodePairs_*` | 388 バッチグラフ構成で反例 0 |
| **A2** `SelfLoopAbsence` | `radiusgraphEdge(selfLoop=False)` | 388 バッチグラフ構成で反例 0 |
| **A3** `DirectedEdgeSymmetry` | 対称距離行列に基づく半径グラフ | 388 バッチグラフ構成で反例 0 |
| **A4** `BatchEdgePartitionExact` | `edge2batchNumEdges` によるバッチ毎辺数集計 | 388 バッチグラフ構成で反例 0 |
| **A5** `MultiBatchNodeConservation` | `make_multiBatches` によるサブグラフ再分割 | 388 バッチグラフ構成 × 複数チャンクサイズで反例 0 |
| **A6** `ZeroSnapshotLeakage` | `batchedSubset` による軌跡単位分割 | 191 分割パターンで反例 0 |

---

## 5. SMT-LIB2 検証条件 (`formal/smt/periodic_and_indexing.smt2`)

Z3 / CVC5 で直接実行可能な SMT-LIB v2.6 形式の 6 つの検証条件を記述した：

| VC ID | ロジック | 期待判定 | 検証対象 |
|---|---|---|---|
| **VC-1** | `QF_LRA` | `unsat` | `euclidDistance_periodic` の値域不変条件 $-L/2 < \Delta r_{\text{MIC}} \le L/2$ |
| **VC-2** | `QF_LRA` | `sat` | カットローカス $r_1 - r_2 = L/2$ での反交換律破れの具体証人存在性 |
| **VC-3** | `QF_NRA` | `unsat` | `norm_dr` 成分クランプの2乗対称性 $\text{clamp}(x,\varepsilon)^2 = \text{clamp}(-x,\varepsilon)^2$ |
| **VC-4** | `QF_LIA` | `unsat` | `edge2batchNumEdges` のバッチID復元完全性 |
| **VC-5** | `QF_NIA` | `unsat` | `myDataset` の `(batch, t) <-> idx` 全単射と $t + \text{delayTruth} < N_t$ 安全性 |
| **VC-6** | `QF_LIA` | `unsat` | 異種混合モデル粒子種別配分 $n_0 + n_1 = N$ の保存則 |

---

## 6. 静的 AST 監査および修正優先度提言

`formal/verify/verify_relational_and_ast.py` により、仕様書 [第8章](./SPECIFICATION.md#8-現行実装の欠陥仕様乖離監査-implementation-audit) の全 16 件（A-01〜A-16）がリポジトリ実コード上に存在することを機械的に裏付けた。特に実運用・再現実験へ直接影響する優先度の高い修正推奨項目は以下の通りである：

1. **最優先 (Critical / 評価・実行破綻)**:
   - **A-15 (`calcError` ノートブック)**: `[dgl.graph(...)] * len(ns)` を `[dgl.graph(...) for _ in ns]` へ修正（現状では複数バッチ評価時に全バッチが最終バッチへ上書きされる）。
   - **A-11 (`multitypedCollectiveMotion_utils.py`)**: `run_ODEsimulate` から `score_truth` を返却し `calcLoss` に引数渡しする。
   - **A-12 (`multitypedCollectiveMotion_reSimulate.py`)**: `BrownianInterval` の `size` を `(x0.shape[0], N_dim - 1)` へ修正。
2. **高優先 (High / 学習効率・CLI・勾配伝播)**:
   - **A-10 (`multitypedCollectiveMotion_nonParametricODE2Dsym_clarified.py`)**: `init_SDEwrappers` の `N_batch_edgeUpdate=1` ハードコードを `N_batch_edgeUpdate=N_batch_edgeUpdate` へ修正。
   - **A-09 (学習スクリプト CLI)**: 重複する `--bm_levy` 登録を削除。
   - **A-08 (`sample_modules.py`)**: `pAndLogit2KLdiv` の `torch.tensor(list(...))` を `torch.stack(...)` に変更し自動微分グラフを保持。
   - **A-05 (`wrapper_modules.py`)**: `createEdge(gr, args)` を `createEdge(gr, args=args)` のキーワード引数呼び出しへ修正。
   - **A-02 / A-03 (`utils.py`)**: `flattenInList(None, sample)` を `torch.empty([0], ...)` に、`main_parser.add_argument` に `return parser` を追加。
3. **中優先 (Medium / 状態整合性・デバイス安全性)**:
   - **A-04 (`graph_utils.py`)**: `createEdge` で `self.loadGraph(out[0])` を `update_adjacency` の**後**に実行。
   - **A-06 (`sample_modules.py`)**: `reset_multiBatch` 内で `self.scoreCalcModule.def_selfloop_batch(multiBatch=self.multiBatch)` を同期更新。
   - **A-01 (`utils.py`)**: `euclidDistance_periodic` で `self.register_buffer("periodicLength", ...)` を使用。
   - **A-13 / A-14 / A-16**: `reSimulate` 時の `edgeConditionModule.periodicLength` 同期、`makeGraphDataLoader` 引数の反映、`useScore` フォールバック後の `reset_forceUpdateMode(False)` 復元。
