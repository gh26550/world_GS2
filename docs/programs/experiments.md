# 比較用・旧経路

[全体説明へ戻る](../program_files_ja.md)

## `experiments/__init__.py`

[ソースを開く](../../experiments/__init__.py)

パッケージの構成を定義する。単独で本生成を起動する入口ではない。

## `experiments/evaluate_generality.py`

[ソースを開く](../../experiments/evaluate_generality.py)

固定条件の複数部屋評価を実行し、入力回復・進捗・結果ページを保存する。

**主要な定義**：`save`、`hashes`、`progress`、`page`、`recover_inputs`、`main`。

## `experiments/generality_metrics.py`

[ソースを開く](../../experiments/generality_metrics.py)

保留した合成視点で描画忠実度を測る。実世界の正解形状に対する精度評価ではない。

**主要な定義**：`camera_key`、`run`。

## `experiments/independent_teachers.py`

[ソースを開く](../../experiments/independent_teachers.py)

視点ごとに画像を生成する比較用の旧pipeline。標準生成からは呼び出さない。

**主要な定義**：`run`。

## `experiments/legacy/__init__.py`

[ソースを開く](../../experiments/legacy/__init__.py)

パッケージの構成を定義する。単独で本生成を起動する入口ではない。

## `experiments/legacy/local_room_views.py`

[ソースを開く](../../experiments/legacy/local_room_views.py)

旧ローカル視点教師生成と検証、旧参照実験への引継ぎ。標準生成からは呼び出さない。

**主要な定義**：`sha`、`write`、`load_proxy`、`validate_local`、`generate_room_views`、`generate_local_scene`。

## `experiments/legacy/worldgs/__init__.py`

[ソースを開く](../../experiments/legacy/worldgs/__init__.py)

パッケージの構成を定義する。単独で本生成を起動する入口ではない。

## `experiments/legacy/worldgs/controlled_finish.py`

[ソースを開く](../../experiments/legacy/worldgs/controlled_finish.py)

比較実験の教師取得済み段階から学習・評価を再開する。

**主要な定義**：`finish`。

## `experiments/legacy/worldgs/controlled_metrics.py`

[ソースを開く](../../experiments/legacy/worldgs/controlled_metrics.py)

共通視点の深度・描画を比較する。未取得RGBを正解として捏造しない。

**主要な定義**：`evaluate`。

## `experiments/legacy/worldgs/controlled_object_eval.py`

[ソースを開く](../../experiments/legacy/worldgs/controlled_object_eval.py)

凍結済みチェックポイントを物体が見える独立視点から評価する。

**主要な定義**：`evaluate`。

## `experiments/legacy/worldgs/controlled_revision.py`

[ソースを開く](../../experiments/legacy/worldgs/controlled_revision.py)

固定メッシュに対する可視性診断と条件を揃えたGS比較実験を管理する。

**主要な定義**：`dump`、`digest`、`project_overlap`、`camera_quality`、`assess_v4`、`clone_tree`、`run`、`main`。

## `experiments/legacy/worldgs/mesh_pipeline.py`

[ソースを開く](../../experiments/legacy/worldgs/mesh_pipeline.py)

簡易メッシュシーン生成と接触画像の作成をまとめる補助経路。

**主要な定義**：`generate_mesh_scene`、`make_contact`。

## `experiments/legacy/worldgs/pipeline.py`

[ソースを開く](../../experiments/legacy/worldgs/pipeline.py)

旧来の生成入口と互換呼出しを保持する。現在の標準入口はworldgs3.orchestrator。

**主要な定義**：`Models`、`generate_legacy`、`generate`。

## `experiments/legacy/worldgs/prompt_scene.py`

[ソースを開く](../../experiments/legacy/worldgs/prompt_scene.py)

プロンプト物体一覧から簡易メッシュ・共有外観を作る補助的な生成経路。

**主要な定義**：`AppearanceRenderer`、`generate_prompt_scene`。

## `experiments/legacy/worldgs/reference_pipeline.py`

[ソースを開く](../../experiments/legacy/worldgs/reference_pipeline.py)

教師実験の初期化、候補収集、データ検証・再利用・梱包・レビューを提供する比較用基盤。

**主要な定義**：`sha`、`write`、`boundaries`、`validate_reference_dataset`、`prepare_reference_experiment`、`initialize_experiment`、`render_benchmark`、`collect_candidates`、`write_review`、`uses_rgb`、`training_view_source`、`package_dataset`、`reuse_reference_evidence`、`run_reference_experiment`、`evaluate_reference_experiment`、`export_accepted_references`。

## `experiments/legacy/worldgs/reference_review.py`

[ソースを開く](../../experiments/legacy/worldgs/reference_review.py)

保存された採否証拠から理由を説明するHTMLを作る。閾値を変更する処理ではない。

**主要な定義**：`name`、`missing_edges`、`diagnostic`、`write_review`。

## `experiments/legacy/worldgs/room_pipeline.py`

[ソースを開く](../../experiments/legacy/worldgs/room_pipeline.py)

部屋ベースの補助生成処理をまとめる。

**主要な定義**：`generate_room`。

## `experiments/legacy/worldgs/semantic_revision.py`

[ソースを開く](../../experiments/legacy/worldgs/semantic_revision.py)

新規RGB教師の意味整合を比較する補助監査。

**主要な定義**：`audit`。

## `experiments/legacy/worldgs/train.py`

[ソースを開く](../../experiments/legacy/worldgs/train.py)

旧来のGS学習・評価関数。標準の共有表面学習はworldgs3側で実行する。

**主要な定義**：`train`、`evaluate`。

## `experiments/legacy/worldgs/train_mesh.py`

[ソースを開く](../../experiments/legacy/worldgs/train_mesh.py)

メッシュの複数位置描画を教師とする、位置も学習可能なGS比較経路。

**主要な定義**：`normal_quaternions`、`confidence_loss`、`foreground_coverage_loss`、`training_frame_index`、`train_mesh`。

## `experiments/legacy/worldgs/train_teacher.py`

[ソースを開く](../../experiments/legacy/worldgs/train_teacher.py)

変更不能なメッシュ表面サンプル上でGaussian外観を学習する比較経路。

**主要な定義**：`validate_teacher`、`train_teacher`。
