# 保守・検証用の内部ツール

[全体説明へ戻る](../program_files_ja.md)

## `tools/__init__.py`

[ソースを開く](../../tools/__init__.py)

パッケージの構成を定義する。単独で本生成を起動する入口ではない。

## `tools/download_models.py`

[ソースを開く](../../tools/download_models.py)

Qwen3.5とDA3の必要ファイルをHugging Faceキャッシュへ取得する。実行時にダウンロードが始まる補助スクリプト。

## `tools/regenerate_mesh.py`

[ソースを開く](../../tools/regenerate_mesh.py)

初期画像と既存資産から、通常生成と共通のマスク修正・再投影経路でメッシュを再構築する。

**主要な定義**：`run`。

## `tools/setup_backend.py`

[ソースを開く](../../tools/setup_backend.py)

外部バックエンドとモデルの不足を確認し、公式配布元からの復元を補助する。

**主要な定義**：`main`。

## `tools/setup_models.py`

[ソースを開く](../../tools/setup_models.py)

分離したモデル実行環境の準備とモデルキャッシュ取得を補助する。

**主要な定義**：`main`。

## `tools/verify_shared_scene.py`

[ソースを開く](../../tools/verify_shared_scene.py)

完成結果の全教師を再描画し、共有観測、固定形状、Unity出力を検証する。

**主要な定義**：`verify`。
