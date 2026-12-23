# world_GS2

プロンプトから部屋全体の初期画像を作り、メッシュ・共同配置・共有外観を構築し、同じシーンから取得した200視点で3DGSを学習する研究用実装です。

**利用者向けの実行入口は `run_local.py` に統一しました。** [ファイル別説明](docs/program_files_ja.md)と[移動対応表](docs/reorganization_ja.md)を参照してください。

## Ubuntuで実行

```bash
cd '/home/dpc7/world_GS2-main'
python3 run_local.py --verify-export
python3 run_local.py --doctor
python3 -u run_local.py \
  --prompt 'A classroom with a blackboard at the front.' \
  --output runs/classroom_new_001 \
  --teachers 200 --camera-budget 480 --steps 4000 --seed 22031
```

既定値は `local_config.py`、各環境の場所は `local_environment.json` です。新しいプロンプトには新しい出力先を指定します。同一入力・同一設定で中断箇所から再開するときだけ `--resume` を付けます。`--prepare-only` はメッシュとカメラ準備までで止めます。

Windowsでも `python run_local.py ...` を使います。設定済みのWSL内の実行元へ引数を渡します。別PCでは `local_environment.json` のLinux実行元と各Python・バックエンドの場所を更新してください。

## 検証・保守も同じ入口

```bash
python3 run_local.py --action test
python3 run_local.py --action smoke
python3 run_local.py --action review --output runs/classroom_new_001
python3 run_local.py --action export-unity --output runs/classroom_new_001
python3 run_local.py --action verify-result --output runs/classroom_new_001

# 必要な場合に行う環境準備
python3 run_local.py --action setup-backend --download

# 既存初期画像を使ったメッシュの再構築
python3 run_local.py --action rebuild-mesh \
  --source-scaffold runs/元_proposals_scaffold --output runs/新メッシュ
```

`test` はCPU回帰テスト、`smoke` は実GPUでの小規模学習・Unity用PLY・再開確認です。`verify-result` は完成教師の再描画による整合確認です。全視点の視覚品質を保証するものではありません。

## フォルダ構成

| 場所 | 役割 |
|---|---|
| `run_local.py` | 通常生成・保守・検証・Windows起動の統一入口 |
| `local_config.py` | 利用者のプロンプト・出力先・既定設定 |
| `worldgs/` | 初期画像の解析、分割、復元、共同配置、接地・支持・遮蔽 |
| `worldgs3/` | 通常生成の内部CLI、共有教師、GS、Unity・HTML |
| `tools/` | 環境準備・メッシュ再構築・結果検証の内部実装 |
| `experiments/` | 比較用・旧生成・旧学習。標準生成からは読み込まない |
| `archive/` | 整理前原本ZIPと未使用の旧テンプレート |
| `tests/` | 回帰テストと入力例 |
| `environment/`, `docs/` | 実測環境・検証記録、ファイル説明・修正記録 |

旧入口の互換ラッパーは残していません。共通関数だけを処理内容不変で取り出し、旧経路を `experiments` に分離しました。詳細は[移動対応表](docs/reorganization_ja.md)に掲載しています。

## 生成フロー

1. プロンプトから部屋全体の初期参照画像を生成。
2. 物体一覧・マスク・遮蔽・支持関係を推定。復元前に重複候補・退化マスクを検査・修正してからSAM3Dで復元。
3. 再投影と深度で部屋・物体を共同配置。複数接点、支持・取り付け、干渉を確認。
4. メッシュと初期画像の外観を一つの共有表面へ統合。
5. **同じ凍結シーンから200視点の教師を描画**。
6. メッシュ表面にGaussianを配置。標準surface v2では中心・姿勢を固定し、制限した接線方向サイズ・不透明度・RGBを最適化。
7. `scene.ply`、`scene_unity.ply`、カメラ、比較HTMLを保存。

今回の整理では、生成アルゴリズム・設定・処理順を変更していません。単眼の未観測面、寸法、接点には不確かさが残ります。未解決の接触や配置誤りを、合格に見せる補正で隠すものではありません。照明は外観に焼き込まれ、UnityライトによるPBR再照明には対応しません。

## 想定環境

WSL2 Ubuntu 22.04、RTX 5070 Ti（約16GB）、PyTorch 2.7.1+cu128、CUDA Toolkit 12.9、gsplat 1.6.0（architecture 12.0）で動作確認しています。モデル主環境はPython 3.10、SAM3は3.12、SAM3Dは3.11、ComfyUIは3.12に分離しています。

使用モデルはFLUX.2-klein-base-9b-fp8、Qwen3.5-4B、DA3-LARGE、SAM3、SAM 3D Objectsです。モデル重み、認証情報、外部モデル本体、生成済みの大容量PLYは同梱しません。公式配布元の利用条件に従って取得してください。

`environment/` のパッケージ一覧は実測記録で、4環境を一つへ導入する指定ではありません。独自ビルドも含み、新規PCでの完全自動構築は未検証です。Python環境のパスには空白を入れないでください。

## UnityとHTML

内部OpenCV系のY下向きをUnity用Y上向きへ変換し、位置・回転・SH・カメラに同じ規則を適用します。`scene_unity.ply` からアセットを作り、描画物体と親のTransformは位置0・回転0・スケール1にします。

出力されたC#スクリプトと `cameras_unity.json` でカメラを作り、`camera_review.html` と同じIDで比較してください。PNG自体は反転しません。通常PLYと混同したり、変換済みPLYを二重変換したりしないでください。

GitHub上ではHTMLは実行されないため、生成フォルダ内で開きます。`examples/hotel_multicontact_20261216/` は過去の公開サンプルで、現行の教室結果ではありません。

関連資料：[配置高速化](docs/alignment_speed.md)、[関係受渡し](docs/relation_contract_v2.md)、[部屋境界](docs/room_enclosure_v3.md)。

[復元前の重複・微小マスク修正](docs/reconstruction_preflight_ja.md)では、照合条件、再分割、復元済み資産の再利用と検証結果を説明しています。
