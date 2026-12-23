# 生成フローを変えない実行入口の整理

## 利用する場所

```text
run_local.py          利用者向けの唯一の実行入口（Windowsも同じ）
local_config.py       利用者設定
worldgs/              画像・マスク・メッシュ・配置の共通処理
worldgs3/             通常生成の内部CLI・共有教師・GS・Unity
tools/                環境準備・再構築・検証の内部ツール
experiments/          比較・旧生成・旧学習
archive/              整理前原本ZIPと未使用の旧テンプレート
tests/                回帰テスト
```

生成入口と保守ツールをルートから分離しました。通常生成のアルゴリズム、閾値、物体数、教師数、プロンプト、seed、配置の目的関数は変更していません。

## 移動したファイル

| 旧パス | 新パス |
|---|---|
| `worldgs/controlled_finish.py` | `experiments/legacy/worldgs/controlled_finish.py` |
| `worldgs/controlled_metrics.py` | `experiments/legacy/worldgs/controlled_metrics.py` |
| `worldgs/controlled_object_eval.py` | `experiments/legacy/worldgs/controlled_object_eval.py` |
| `worldgs/controlled_revision.py` | `experiments/legacy/worldgs/controlled_revision.py` |
| `worldgs/semantic_revision.py` | `experiments/legacy/worldgs/semantic_revision.py` |
| `worldgs/pipeline.py` | `experiments/legacy/worldgs/pipeline.py` |
| `worldgs/train.py` | `experiments/legacy/worldgs/train.py` |
| `worldgs/train_mesh.py` | `experiments/legacy/worldgs/train_mesh.py` |
| `worldgs/train_teacher.py` | `experiments/legacy/worldgs/train_teacher.py` |
| `worldgs/mesh_pipeline.py` | `experiments/legacy/worldgs/mesh_pipeline.py` |
| `worldgs/room_pipeline.py` | `experiments/legacy/worldgs/room_pipeline.py` |
| `worldgs/prompt_scene.py` | `experiments/legacy/worldgs/prompt_scene.py` |
| `worldgs/reference_pipeline.py` | `experiments/legacy/worldgs/reference_pipeline.py` |
| `worldgs/reference_review.py` | `experiments/legacy/worldgs/reference_review.py` |
| `generate_scene.py` | `worldgs3/launcher.py` |
| `generate_shared_scene.py` | `worldgs3/shared_generation.py` |
| `config.py` | `worldgs3/defaults.py` |
| `evaluate_generality.py` | `experiments/evaluate_generality.py` |
| `generality_metrics.py` | `experiments/generality_metrics.py` |
| `setup_backend.py` | `tools/setup_backend.py` |
| `setup_models.py` | `tools/setup_models.py` |
| `download_models.py` | `tools/download_models.py` |
| `regenerate_mesh.py` | `tools/regenerate_mesh.py` |
| `verify_shared_scene.py` | `tools/verify_shared_scene.py` |
| `worldgs/camera_review_template.html` | `archive/legacy_templates/camera_review_template.html` |

さらに、`worldgs3/pipeline.py` の独立画像教師の比較経路を `experiments/independent_teachers.py`、`worldgs/local_room.py` の旧視点教師生成を `experiments/legacy/local_room_views.py` へ分離しました。標準の準備モードと `create_local_proxy` 本体は維持しています。

`launch_from_windows.py` はWindows起動をrun_localへ統合したため、現行ツリーから削除しました。旧入口を呼ぶ互換ラッパーは残していません。原本はZIPに保管しています。参照元のなかった旧HTMLテンプレートも現行パッケージから外しました。

## 共通関数を分離した理由

比較用コードを通常生成がimportしていたため、以下を内容不変で取り出しました。

| 新しい共通モジュール | 旧定義 |
|---|---|
| worldgs/model_adapter.py | pipeline.Models |
| worldgs/gaussian_geometry.py | train_mesh.normal_quaternions |
| worldgs/camera_metrics.py | controlled_revision.camera_quality |
| worldgs/render_utils.py | reference_pipeline.boundaries |
| worldgs/contact_sheet.py | mesh_pipeline.make_contact |

関数・クラスのASTを整理前原本と照合するテストを追加しています。位置合わせ、接地・取り付け、共有外観、表面サンプリング、GS学習、Unity変換もimport先以外のASTが一致することを確認します。

## 実行方法

```bash
cd '/home/dpc7/world_GS2-main'
python3 run_local.py --verify-export
python3 run_local.py --doctor
python3 -u run_local.py --prompt 'A classroom with a blackboard at the front.' --output runs/classroom_new_001 --teachers 200 --camera-budget 480 --steps 4000 --seed 22031

python3 run_local.py --action test
python3 run_local.py --action smoke
python3 run_local.py --action review --output runs/classroom_new_001
python3 run_local.py --action export-unity --output runs/classroom_new_001
python3 run_local.py --action verify-result --output runs/classroom_new_001
```

Windowsでも `python run_local.py ...` として同じ引数を指定すると、local_environment.jsonで指定したWSLの実行元へ渡します。環境準備は `--action setup-backend --download`、メッシュ再構築は `--action rebuild-mesh --source-scaffold ... --output ...` です。

`--resume`の入力一致検査は維持しています。生成済みフォルダを書き換えたり、整理前の出力に別設定を混ぜる処理はありません。

## 動作確認の範囲

結果は [environment/entrypoint_cleanup_verification.json](../environment/entrypoint_cleanup_verification.json) に記録します。CPUテストに加えて、GPUの小規模学習・PLY出力、既存200教師の共有観測確認を行います。新規プロンプトから画像・全物体復元を再度一式生成する品質試験とは区別します。Windowsの実際のWSL起動とUnity Editorでの表示は今回のLinux側動作確認には含みません。

## 今回の確認結果

- CPU回帰テスト **278件通過**。
- 元コードとの共通関数・主要処理本体・生成引数・環境・準備処理の一致を確認。
- 統一入口から環境診断、GPUのRGB学習・PLY・再開確認が通過。
- 標準surface v2もGPUで30ステップ実行し、メッシュアンカー固定・共分散学習・Unity用PLY・再開を確認。
- 同じ既存メッシュで通常準備を実行。教師目標200、カメラ予算480、40万点を維持し、元メッシュ・配置・初期画像が不変であることを確認。
- 既存教師200枚を全視点で再描画し、不一致0。
- 比較用21モジュールのimportを確認。通常生成の静的依存から比較・旧経路が除外されていることを確認。

追加GPU検証で一度、通常と異なる環境変数によりCUDA再ビルドが発生したため、その検証だけを停止して通常設定で復旧しました。最終確認は通常と同じNUM_CHANNELS・CUDA architecture・MAX_JOBSで実施しています。
