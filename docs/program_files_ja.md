# 現行プログラムのファイル別説明

対象はUbuntuの `/home/dpc7/world_GS2-main` で使用している `world_GS2_20261222_relation_contract_v2` です。実行用マニフェストに登録された **190ファイルすべて**を掲載しています。内訳はPython 184、Unity C# 2、HTMLテンプレート2、回帰テスト入力2です。Pythonにはテスト46ファイルを含みます。

## ファイルごとの説明

各ページに、ファイルの役割、実際の関数・クラス、静的に抽出できる内部参照、ソースへのリンクを掲載しました。

| 分類 | 内容 |
|---|---|
| [実行入口・設定・環境準備](programs/entrypoints.md) | 13ファイル。実行・モデル準備・再生成・検証 |
| [画像解析・分割・メッシュ・配置](programs/worldgs.md) | 104ファイル。`worldgs/` のPythonモジュール |
| [共有教師・GS学習・表示・Unity](programs/worldgs3.md) | 21ファイル。`worldgs3/` のPythonモジュール |
| [回帰テストと入力例](programs/tests.md) | テスト46ファイルと関係推論の入力例2ファイル |
| [Unity・HTML資材](programs/assets.md) | C# 2ファイルとHTMLテンプレート2ファイル |
| [機械可読の全件一覧](programs/file_index.json) | ファイル名、説明、主要定義、内部参照。マニフェストとの網羅性確認用 |

内部参照一覧は条件分岐・関数内部のimportも含みます。すべてが毎回動くことや、実行順序を示すものではありません。別環境のワーカーはimportではなくサブプロセスで呼び出すため、下記の流れも併せて参照してください。

## 通常生成の呼び出し順序

```text
run_local.py
  └─ generate_scene.py（モデル用Pythonで実行）
      └─ worldgs3/orchestrator.py
          ├─ worldgs3/pipeline.py（準備モード）
          │   └─ worldgs/local_room.py
          │       └─ worldgs/learned_scene.py
          │           ├─ image_room.py → 初期画像解析・物体一覧
          │           ├─ scene_relations.py → 関係と復元単位
          │           ├─ asset_worker.py → SAM3・SAM3D
          │           ├─ mask_repair.py / mesh_mask_feedback.py
          │           └─ 組立・共同配置・接地・取り付け・再投影監査
          │   └─ object_cameras.py → 候補カメラと初期Gaussian
          └─ generate_shared_scene.py
              ├─ coherent_reference.py / observed_detail_v2.py
              ├─ shared_surface.py → 一つの共有外観を凍結
              ├─ adaptive_surface_v2.py → 表面サンプル
              ├─ MeshRenderer → 全教師のRGB・深度・有効領域
              └─ worldgs3/train.py → train_surface_v2.py
                  └─ unity_export.py / camera_review.py
```

標準経路の200教師は、**200回独立に画像生成したものではなく、一つの凍結メッシュ・共有外観を異なるカメラから描画した画像**です。初期参照画像そのものも、そのまま別の正解写真として混ぜず、共有外観を構成する証拠として使います。

`worldgs3/pipeline.py` には独立カメラ画像を生成する比較用分岐が残っていますが、標準のorchestratorは準備モードで呼び出し、`generate_shared_scene.py` に渡します。同様に、`worldgs/train_mesh.py` などが存在しても、それが標準学習に使われるとは限りません。

## 各段階の入力と出力

| 段階 | 主なファイル | 入力 → 出力・役割 |
|---|---|---|
| 起動・環境 | `run_local.py`, `generate_scene.py`, `worldgs3/preflight.py` | プロンプト、設定、CLI → ハッシュ検証、モデル環境、バックエンド診断、実行要求 |
| 初期画像 | `local_room.py`, `local_runtime.py`, `local_flux_worker.py` | プロンプト・seed、または指定初期画像 → 元の部屋画像。ローカルComfyUI/FLUXを利用 |
| 観測一覧 | `image_room.py`, `visible_inventory.py`, `entity_inventory.py` | 初期画像 → 物体ID、検出領域、部品関係、画像由来の計画 |
| 分割 | `instance_segmentation.py`, `instance_assignment.py`, `mask_handoff.py`, `mask_repair.py` | 画像・候補・元マスク → 対応付けたマスクと修正履歴。SAM3専用環境を利用 |
| 関係推論 | `scene_relations.py`, `support_evidence.py`, `relation_transport.py` | 画像・全ID → 支持、取り付け、復元単位、採用・保留記録。欠落JSONはunknownに置換しない |
| 物体復元 | `asset_worker.py`, `sam_scene_pose.py` | 画像・有効マスク → SAM3Dの物体メッシュ、共有座標の初期姿勢 |
| 部屋と共同配置 | `room_calibration.py`, `room_enclosure.py`, `front_alignment.py`, `alignment_solver.py` | 深度・マスク・メッシュ → カメラ、部屋境界、初期画像に沿った配置、最適化記録 |
| 接触と遮蔽 | `joint_object_placement.py`, `multicontact_grounding.py`, `attachment_placement.py`, `occlusion_repair.py` | 組立メッシュと画像証拠 → 許容された剛体調整、支持・接触・未解決記録 |
| 再投影 | `scene_mask_audit.py`, `mesh_mask_feedback.py` | 元画像マスクと組立再投影 → 不整合監査、限定した修正と影響資産の再復元 |
| 引継ぎ | `scene_policy.py`, `worldgs3/pipeline.py` | 完成プロキシ → 凍結した `scene_mesh.glb`, `mesh_geometry.npz`, `layout.json`, `source_front.png` |
| カメラ | `object_cameras.py`, `reference_cameras.py`, `camera_expansion.py` | 共有配置・物体形状 → `cameras.json`。候補数と実際の教師数は別 |
| 共有外観 | `coherent_reference.py`, `observed_detail_v2.py`, `shared_surface.py` | 元UV・初期画像・所有領域 → `shared_surface.npz`, `shared_scene.json` |
| 教師取得 | `generate_shared_scene.py`, `worldgs/mesh_scene.py` | 同じ共有シーン・カメラ → `teachers/<ID>/rgb.png`, `guide.png`, `depth.npy`, `valid.npy`, `faces.npy`, `dataset.json` |
| GS学習 | `adaptive_surface_v2.py`, `train_surface_v2.py` | 表面初期点と有効領域付き教師 → 学習状態、`scene.ply`、評価画像。中心は表面アンカーに固定し、共分散・不透明度・RGBを調整 |
| Unity・閲覧 | `unity_export.py`, `camera_review.py`, C#スクリプト | 内部PLYとカメラ → `scene_unity.ply`, `cameras_unity.json`, `coordinate_system.json`, HTML |

表でディレクトリを省略した画像・メッシュ系ファイルは `worldgs/`、共有外観・GS・Unity系は `worldgs3/` にあります。詳細と正確なパスはファイル別ページを参照してください。

## 実行と再開

```bash
cd '/home/dpc7/world_GS2-main'
python3 run_local.py --verify-export
python3 run_local.py --doctor
python3 -u run_local.py \
  --prompt 'A classroom with a blackboard at the front.' \
  --output runs/classroom_new_001 \
  --teachers 200 --camera-budget 480 --steps 4000 --seed 22031
```

同じ要求・同じ入力で再開するときだけ `--resume` を付けます。プロンプト、初期画像、メッシュ、バージョンや設定を変えた場合は新しい出力先を使います。`--prepare-only` はメッシュ・カメラ準備までで止める指定です。

`local_config.py` は `run_local.py` の既定値、`config.py` は `generate_scene.py` の既定値です。どちらで起動するかによって既定プロンプトが異なるため、実験では明示したプロンプトと実行要求を保存してください。

## 設定・環境記録のファイル

以下はプログラムではありませんが、実行・再現に関係します。

| ファイル | 用途 |
|---|---|
| [local_environment.json](../local_environment.json) | Linux実行元、モデル用Python、SAM3/SAM3D/ComfyUI、Blender、外部ソース、配置方式の場所・設定。PCごとに確認する |
| [presets.json](../presets.json) | `run_local.py --case` で選ぶ評価用プロンプト |
| [export_manifest.json](../export_manifest.json) | 実行コード190ファイルのSHA-256。`run_local.py` が改変・欠落を確認する |
| [dependency_manifest.json](../dependency_manifest.json) | 配布対象モジュールと除外した旧モジュール、抽出方法の記録 |
| [repository_manifest.json](../repository_manifest.json) | 公開リポジトリの管理対象ファイルとハッシュの記録 |
| [verification.json](../verification.json) | 回帰検証の結果・実装版の記録。視覚品質の保証ではない |
| [environment_versions.json](../environment_versions.json) | 配布元で記録した環境バージョン |
| [environment/runtime.json](../environment/runtime.json) | OS・GPU・CUDAなどの実測環境 |
| [environment/backends.json](../environment/backends.json) | 外部バックエンドの場所、取得元、分かる範囲のバージョン |
| [environment/](../environment/) の `*.packages.json`, `*.requirements-observed.txt` | models、sam3、sam3d、comfyの4環境に導入済みのパッケージ一覧。単一環境へ一括導入するためのロックファイルではない |
| `environment/*verification.json`, `*validation.json` | 個別修正の検証記録。プログラムが読み込む生成設定とは区別する |
| [backends/workflows/image_flux2_klein_image_edit_9b_base_iterative.json](../backends/workflows/image_flux2_klein_image_edit_9b_base_iterative.json) | ComfyUIのローカル画像編集ワークフロー |
| [tests/fixtures/scene_contract/office_grounding.json](../tests/fixtures/scene_contract/office_grounding.json), [office_plan.json](../tests/fixtures/scene_contract/office_plan.json) | 画像証拠と配置案の対応を確認するテストデータ |

`examples/` のJSON・画像・HTMLは過去の公開サンプルです。現在の実行設定や今回の教室結果ではありません。`docs/` は説明・変更記録です。

## 実行環境と外部ソースの境界

主環境はWSL2 Ubuntu 22.04、RTX 5070 Ti、PyTorch 2.7.1+cu128です。モデル主環境はPython 3.10、SAM3は3.12、SAM3Dは3.11、ComfyUIは3.12に分離しています。既存PCでは `local_environment.json` に実パスを記録しています。

`backends/runtime` 配下のSAM3、SAM3D、ComfyUIやDA3本体、モデル重みは外部依存です。この190ファイルの説明対象にベンダー側の全ソースは含めていません。`runs/` は生成物、`checks/` は検証・修正時の作業記録で、標準プログラムとして配布する対象とは分けています。

## 座標系と検証の注意点

内部はOpenCV系のY下向き、Unity出力はY上向きです。`unity_export.py` が `C=diag(1,-1,1)` に基づき位置・回転・SH・カメラを変換します。Unity用PLYへ変換済みのものを再変換しないでください。Unityの描画物体と親のTransformは、出力契約に合わせて恒等変換で使います。

CPU回帰テストは次で実行します。

```bash
~/.venvs/world-gs2-models/bin/python -m unittest discover -s tests -v
```

今回の同期版では270件が通過しました。これはモデル生成を含む完全通しテストではありません。支持関係の全ID受信、実形状の接触確認、教師の共有シーン由来、座標変換を検証しても、すべての部屋で正しい形状・配置・写真品質になる保証にはなりません。接触未解決の物体は未解決として記録し、合格に見せるための強制変形や基準緩和は行いません。

関連資料：[配置高速化](alignment_speed.md)、[関係受渡しと生成結果](relation_contract_v2.md)、[復元単位と関係](source_relation_mesh.md)、[部屋境界](room_enclosure_v3.md)。
