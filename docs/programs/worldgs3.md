# 標準生成・共有教師・GS・Unity

[全体説明へ戻る](../program_files_ja.md)

## `worldgs3/__init__.py`

[ソースを開く](../../worldgs3/__init__.py)

Pythonパッケージの入口・パッケージ説明。ここで本生成を起動するものではない。

## `worldgs3/adaptive_surface_v2.py`

[ソースを開く](../../worldgs3/adaptive_surface_v2.py)

面積だけでなく形状境界・投影需要・テクスチャ変化からGaussian点数を配分する。

**主要な定義**：`aggregate_demand`、`projected_demand`、`allocation`、`sample`。

## `worldgs3/camera_review.py`

[ソースを開く](../../worldgs3/camera_review.py)

各カメラの3D位置、ガイド、教師、学習後GSを比較できるオフラインHTMLを作る。

**主要な定義**：`build`。

## `worldgs3/coherent_reference.py`

[ソースを開く](../../worldgs3/coherent_reference.py)

元メッシュUVと初期画像を共有表面へ転写し、床・壁など未観測外観をワールド座標で補う。

**主要な定義**：`texel_positions`、`sample_uv`、`planar_color`、`floor_tile`、`complete`。

## `worldgs3/comfy_client.py`

[ソースを開く](../../worldgs3/comfy_client.py)

ローカルComfyUIのHTTP要求、処理待機、画像取得を行う。

**主要な定義**：`ComfyUIClient`。

## `worldgs3/common.py`

[ソースを開く](../../worldgs3/common.py)

JSON保存、ファイルダイジェスト、要求フィンガープリントの共通処理。

**主要な定義**：`digest`、`save`、`fingerprint`。

## `worldgs3/conditioning.py`

[ソースを開く](../../worldgs3/conditioning.py)

初期画像の視点指示を引き継がず、対象カメラ用の外観条件を作る補助処理。

**主要な定義**：`target_camera_context`。

## `worldgs3/defaults.py`

[ソースを開く](../../worldgs3/defaults.py)

内部CLIの既定値。利用者が編集する設定はlocal_config.pyを使う。

## `worldgs3/end_to_end.py`

[ソースを開く](../../worldgs3/end_to_end.py)

完了した本生成の成果物と整合を検証する。単体テストや目視品質評価とは別。

**主要な定義**：`verify`、`main`。

## `worldgs3/launcher.py`

[ソースを開く](../../worldgs3/launcher.py)

内部CLI。生成引数とGPU環境を整理し、標準オーケストレータをモデル用Pythonで起動する。

**主要な定義**：`main`。

## `worldgs3/observation_integrity.py`

[ソースを開く](../../worldgs3/observation_integrity.py)

教師が同一の凍結シーンに由来することを必須のデータ不変条件として確認する。

**主要な定義**：`require_shared_observations`。

## `worldgs3/observed_detail_v2.py`

[ソースを開く](../../worldgs3/observed_detail_v2.py)

所有物体と可視性が一意な初期画像の詳細だけを保存し、隠れた面のUVを不用意に上書きしない。

**主要な定義**：`unambiguous_region`、`preserve`。

## `worldgs3/orchestrator.py`

[ソースを開く](../../worldgs3/orchestrator.py)

標準生成の統括。プロキシとカメラを準備し、共有シーン教師生成へ渡す。再学習時も共有観測を確認する。

**主要な定義**：`run`。

## `worldgs3/pipeline.py`

[ソースを開く](../../worldgs3/pipeline.py)

通常生成のメッシュ・カメラ・初期Gaussian準備。独立教師生成部分はexperimentsへ分離した。

**主要な定義**：`run`。

## `worldgs3/policy.py`

[ソースを開く](../../worldgs3/policy.py)

有効な幾何領域、RGB目的関数、固定データのハッシュ契約を定義する。

**主要な定義**：`geometric_support`、`rgb_objective`、`fixed_digest`。

## `worldgs3/preflight.py`

[ソースを開く](../../worldgs3/preflight.py)

本生成前にモデル、環境、バックエンド等の不足をまとめて検出する。

**主要な定義**：`check`。

## `worldgs3/review.py`

[ソースを開く](../../worldgs3/review.py)

処理途中から閲覧できる静的レビューHTMLを更新する。

**主要な定義**：`update`。

## `worldgs3/sampling.py`

[ソースを開く](../../worldgs3/sampling.py)

物体を動かさず、面積を考慮してメッシュ表面にGaussian初期値を配置する。

**主要な定義**：`sample`。

## `worldgs3/shared_generation.py`

[ソースを開く](../../worldgs3/shared_generation.py)

準備済みの一つの共有シーンから全教師を描画し、標準GS学習へ渡す。旧generate_shared_scene.pyの処理本体を維持する。

**主要な定義**：`main`。

## `worldgs3/shared_surface.py`

[ソースを開く](../../worldgs3/shared_surface.py)

全カメラに共通の表面RGB場を保持し、観測取込み・凍結・描画・保存を行う。

**主要な定義**：`SharedSurface`。

## `worldgs3/smoke.py`

[ソースを開く](../../worldgs3/smoke.py)

CUDAの実際の順伝播・逆伝播とRGB学習、バイナリPLY往復を小規模に確認する。

**主要な定義**：`main`。

## `worldgs3/train.py`

[ソースを開く](../../worldgs3/train.py)

GS学習窓口。データ方針に応じて共有表面学習へ分岐し、評価・PLY・レビューを保存する。

**主要な定義**：`train`。

## `worldgs3/train_surface_v2.py`

[ソースを開く](../../worldgs3/train_surface_v2.py)

中心をメッシュ表面アンカーに固定し、制限した接線方向の共分散、不透明度、RGBを学習する。

**主要な定義**：`train`。

## `worldgs3/unity_export.py`

[ソースを開く](../../worldgs3/unity_export.py)

位置、回転、SH、カメラをOpenCVからUnity座標へ一括変換し、PLYとカメラ・取込説明を出力する。

**主要な定義**：`convert_values`、`camera_record`、`export`。
