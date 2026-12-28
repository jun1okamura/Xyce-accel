# zyce-accel

macOS / Apple Silicon 向け **Xyce（Trilinos / Amesos2）** 高速化・検証プロジェクト。

`ngspice-accel`（BSD-3-Clause）で確立した **Apple `Accelerate.framework` FP64 スパース直接 LU（`SparseFactorizationLU`）＋ 並列 `MT-METIS`（`SparseOrderMTMetis`）** の設計ノウハウを Xyce に応用・検証します。

> **ライセンス分離**: Xyce 本体が GPLv3 系のため、本リポジトリは **GPL-3.0-or-later**（`ngspice-accel` の BSD-3-Clause と明確に分離）としています。

## 開発環境
- Apple M5 Max（18コア / 64 GB Unified Memory）
- macOS `27.2.1` (`26B131`, `arm64`) / CommandLineTools SDK `26.2`
- Apple clang `17.0.0`, `cmake 4.4.5`, `ninja 1.13.2`, `open-mpi 5.0.11`
- Homebrew keg-only（CMake で明示指定）: `libomp 23.1.5`, `bison 3.8.2`, `flex 2.6.4_2`
- その他: `suite-sparse 7.14.1`, `fftw 3.3.11`
- 検証・ベンチスクリプトは **純 Python stdlib** で記述（デフォルト `python3` の `numpy` 非依存）

## 設計方針
- **ゼロ CUDA / ゼロ Metal GPU FP32 LU エミュレーション**
- IEEE-754 **FP64 `SparseFactorizationLU`（macOS 15.5+）** と並列 **`SparseOrderMTMetis`（macOS 26.0+）** を使用
- `Complex_Double` の adjoint 解は `SparseGetTranspose` の `nrhs > 1` バグを回避し、列ごとの `DenseVector_Complex_Double` ループで実装
- まず Xyce 自身の並列機能（`KLU2`, `ShyLU_Basker`, OpenMPI, `Belos`）をベースライン実測し、LU 分解がボトルネックであれば `Amesos2` への `Accelerate` バックエンド追加を設計・実装

## ターゲット構成
- **Xyce**: `Release-7.10`（CMake ビルド）
- **Trilinos**: `trilinos-release-16-1-0`（Xyce 公式テスト済み上限 `16.1`、BLAS/LAPACK = `-framework Accelerate`）
- **ASAP7 7nm FinFET**: Xyce 組み込みのネイティブ `BSIM-CMG`（`LEVEL=107` / `108` / `110` / `111`）で比較予定（Xyce は OSDI 動的ロード非対応）

## ディレクトリ構成
- `scripts/` : ビルド・セットアップ用スクリプト
- `bench/` : ベンチマーク変換・実行・波形比較スクリプト（純 stdlib）
- `patches/` : Trilinos / Xyce 向けパッチ（GPL-3.0-or-later）
- `src/` : ソルババックエンド実装（`Amesos2` Apple Accelerate 統合等）
- `docs/` : 設計メモ・ベンチマーク記録
