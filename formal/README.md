# `formal/` — 形式仕様・機械検証アーティファクト

`collectiveMotionNN` リポジトリに対する形式仕様（TLA+, Alloy 6, SMT-LIB2）および実行可能な機械検証スイート（SymPy 記号証明・状態空間モデルチェッカ・有界関係検査・静的 AST 監査）を格納するディレクトリです。

## ディレクトリ構成

```text
formal/
├── README.md                                  # 本ファイル
├── tla/
│   ├── EdgeRefreshProtocol.tla                # TLA+ 仕様: 動的辺更新プロトコル (SPEC / IMPL 切替対応)
│   ├── EdgeRefreshProtocol.cfg                # TLC 設定: 理想仕様モード (8安全不変条件)
│   ├── EdgeRefreshProtocol_ImplAudit.cfg      # TLC 設定: 現行実装監査モード (反例生成用)
│   ├── TrainingPipeline.tla                   # TLA+ 仕様: 学習・勾配累積・検証・保存パイプライン
│   └── TrainingPipeline.cfg                   # TLC 設定: 6安全不変条件
├── alloy/
│   └── CollectiveMotionGraph.als              # Alloy 6 仕様: バッチグラフ・辺候補・データセット分割
├── smt/
│   └── periodic_and_indexing.smt2             # SMT-LIB2 検証条件 (VC-1 〜 VC-6)
└── verify/
    ├── verify_symbolic_proofs.py              # SymPy 記号証明 + SciPy/NumPy 数値交差検証 (T-1 〜 T-9)
    ├── verify_state_machines.py               # TLA+ 仕様の BFS 網羅モデルチェッカ
    ├── verify_relational_and_ast.py           # Alloy 有界関係検査 + ソースコード静的 AST 監査 (A-01 〜 A-16)
    ├── run_all_verifications.py               # 全検証スイートの一括実行ドライバ
    └── verification_summary.json              # 直近の検証実行結果サマリ (JSON)
```

## 実行方法

### 1. Python 機械検証スイート（PyTorch / DGL 不要、`sympy`・`numpy`・`scipy` のみ）

```powershell
python formal/verify/run_all_verifications.py --json
```

### 2. TLA+ モデルチェッカ (TLC, `tla2tools.jar` がある場合)

```powershell
# 理想仕様の検証（反例なし）
java -cp tla2tools.jar tlc2.TLC -config formal/tla/EdgeRefreshProtocol.cfg formal/tla/EdgeRefreshProtocol.tla
java -cp tla2tools.jar tlc2.TLC -config formal/tla/TrainingPipeline.cfg formal/tla/TrainingPipeline.tla

# 現行実装の欠陥反例トレース生成
java -cp tla2tools.jar tlc2.TLC -config formal/tla/EdgeRefreshProtocol_ImplAudit.cfg formal/tla/EdgeRefreshProtocol.tla
```

### 3. Alloy Analyzer 6

`formal/alloy/CollectiveMotionGraph.als` を Alloy Analyzer 6 で開き、`Execute All` を実行します（6件の `check` アサーション + 1件の `run` インスタンス生成）。

### 4. SMT ソルバ (Z3 / CVC5)

```powershell
z3 formal/smt/periodic_and_indexing.smt2
# 期待出力: unsat, sat, unsat, unsat, unsat, unsat
```

## 関連ドキュメント

- 包括的仕様書: [docs/SPECIFICATION.md](../docs/SPECIFICATION.md)
- 形式検証結果レポート: [docs/FORMAL_METHODS_REPORT.md](../docs/FORMAL_METHODS_REPORT.md)
