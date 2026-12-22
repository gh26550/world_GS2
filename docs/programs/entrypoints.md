# 実行入口・設定・環境準備

[全体説明へ戻る](../program_files_ja.md)

以下は実際のソースから抽出した関数・クラスと、その役割です。関数一覧はファイル直下の定義を示し、内部の補助関数・クラスメソッドは省略しています。

## `config.py`

[ソースを開く](../../config.py)

generate_scene.py用の既定プロンプト・出力先・生成設定を定義する。

**構成**：設定値、またはファイル直下で動作する処理。利用前にソースの実行条件を確認する。

## `download_models.py`

[ソースを開く](../../download_models.py)

Qwen3.5とDA3の必要ファイルをHugging Faceキャッシュへ取得する。実行時にダウンロードが始まる補助スクリプト。

**構成**：設定値、またはファイル直下で動作する処理。利用前にソースの実行条件を確認する。

## `evaluate_generality.py`

[ソースを開く](../../evaluate_generality.py)

固定条件の複数部屋評価を実行し、入力回復・進捗・結果ページを保存する。

**主要な定義**：`save`、`hashes`、`progress`、`page`、`recover_inputs`、`main`。

## `generality_metrics.py`

[ソースを開く](../../generality_metrics.py)

保留した合成視点で描画忠実度を測る。実世界の正解形状に対する精度評価ではない。

**主要な定義**：`camera_key`、`run`。

**コード上の内部参照**：[worldgs/local_room.py](../../worldgs/local_room.py)、[worldgs/mesh_scene.py](../../worldgs/mesh_scene.py)、[worldgs3/observation_integrity.py](../../worldgs3/observation_integrity.py)、[worldgs3/shared_surface.py](../../worldgs3/shared_surface.py)。

## `generate_scene.py`

[ソースを開く](../../generate_scene.py)

生成CLI。引数を読み、空白のないモデル環境で本処理を起動する。

**主要な定義**：`main`。

## `generate_shared_scene.py`

[ソースを開く](../../generate_shared_scene.py)

準備済みメッシュに共有外観を構築し、同一シーンの教師RGB・深度・有効マスクを作り、GS学習へ渡す。

**主要な定義**：`main`。

**コード上の内部参照**：[worldgs/local_room.py](../../worldgs/local_room.py)、[worldgs/mesh_scene.py](../../worldgs/mesh_scene.py)、[worldgs3/adaptive_surface_v2.py](../../worldgs3/adaptive_surface_v2.py)、[worldgs3/coherent_reference.py](../../worldgs3/coherent_reference.py)、[worldgs3/common.py](../../worldgs3/common.py)、[worldgs3/observation_integrity.py](../../worldgs3/observation_integrity.py)、[worldgs3/review.py](../../worldgs3/review.py)、[worldgs3/shared_surface.py](../../worldgs3/shared_surface.py)、[worldgs3/train.py](../../worldgs3/train.py)。

## `launch_from_windows.py`

[ソースを開く](../../launch_from_windows.py)

WindowsからWSL上の同じ実行入口を呼ぶ。

**主要な定義**：`main`。

## `local_config.py`

[ソースを開く](../../local_config.py)

run_local.pyの既定プロンプト、出力先、200教師・480候補・4000ステップなどを定義する。

**構成**：設定値、またはファイル直下で動作する処理。利用前にソースの実行条件を確認する。

## `regenerate_mesh.py`

[ソースを開く](../../regenerate_mesh.py)

初期画像と既存資産から、通常生成と共通のマスク修正・再投影経路でメッシュを再構築する。

**主要な定義**：`run`。

**コード上の内部参照**：[worldgs/front_alignment.py](../../worldgs/front_alignment.py)、[worldgs/learned_scene.py](../../worldgs/learned_scene.py)、[worldgs/local_room.py](../../worldgs/local_room.py)、[worldgs/mask_handoff.py](../../worldgs/mask_handoff.py)、[worldgs/mesh_mask_feedback.py](../../worldgs/mesh_mask_feedback.py)、[worldgs/mesh_scene.py](../../worldgs/mesh_scene.py)、[worldgs/scene_relations.py](../../worldgs/scene_relations.py)、[worldgs/teacher_geometry.py](../../worldgs/teacher_geometry.py)。

## `run_local.py`

[ソースを開く](../../run_local.py)

推奨実行入口。配布コードのハッシュ照合、環境診断、設定読込後に生成CLIへ受け渡す。

**主要な定義**：`verify_export`、`main`。

## `setup_backend.py`

[ソースを開く](../../setup_backend.py)

外部バックエンドとモデルの不足を確認し、公式配布元からの復元を補助する。

**主要な定義**：`main`。

## `setup_models.py`

[ソースを開く](../../setup_models.py)

分離したモデル実行環境の準備とモデルキャッシュ取得を補助する。

**主要な定義**：`main`。

## `verify_shared_scene.py`

[ソースを開く](../../verify_shared_scene.py)

完成結果の全教師を再描画し、共有観測、固定形状、Unity出力を検証する。

**主要な定義**：`verify`。

**コード上の内部参照**：[worldgs/local_room.py](../../worldgs/local_room.py)、[worldgs/mesh_scene.py](../../worldgs/mesh_scene.py)、[worldgs3/observation_integrity.py](../../worldgs3/observation_integrity.py)、[worldgs3/shared_surface.py](../../worldgs3/shared_surface.py)。
