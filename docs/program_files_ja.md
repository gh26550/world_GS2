# 現行プログラムのファイル別説明

通常の利用者向け実行入口は **`run_local.py` 一つ**です。`local_config.py` は編集する設定ファイルであり、実行入口ではありません。モデル呼出しなどの内部モジュール、保守ツール、比較・旧経路、テストは別の場所に分けました。

## ファイル別一覧

| 分類 | ファイル数 |
|---|---:|
| [統一実行入口と利用者設定](programs/entrypoints.md) | 2 |
| [画像解析・メッシュ・配置の内部処理](programs/worldgs.md) | 97 |
| [標準生成・共有教師・GS・Unity](programs/worldgs3.md) | 24 |
| [保守・検証用の内部ツール](programs/tools.md) | 6 |
| [比較用・旧経路](programs/experiments.md) | 21 |
| [回帰テストと入力例](programs/tests.md) | 54 |
| [Unity・HTML資材](programs/assets.md) | 3 |

マニフェスト対象は計207ファイルです。比較・テストを含めた管理数であり、毎回実行するファイル数ではありません。[機械可読の全件一覧](programs/file_index.json)と[移動前後の対応表](reorganization_ja.md)も参照してください。

## 標準生成の呼び出し順

```text
run_local.py
 └─ worldgs3.launcher（モデル用Python）
     └─ worldgs3.orchestrator
         ├─ worldgs3.pipeline（準備モード）
         │   ├─ worldgs.local_room → worldgs.learned_scene
         │   │   ├─ 初期画像、一覧、SAM3分割、SAM3D復元
         │   │   └─ 共同配置、接地・支持・取り付け、マスク再投影
         │   └─ カメラ候補、表面Gaussian初期値
         └─ worldgs3.shared_generation
             ├─ 共有外観を一つのシーンへ凍結
             ├─ 全200視点のRGB・深度・有効領域を描画
             └─ worldgs3.train → train_surface_v2
                 └─ Unity用PLY・カメラ・HTML
```

初期画像→メッシュ→カメラ→共有外観→同じシーンの200教師→GSという生成方式は維持しています。教師を200回独立生成する方式へ変更したものではありません。`experiments/` と `archive/` は標準生成から読み込みません。

## 段階別の入出力

| 段階 | 入力 → 出力 | 主な内部ファイル |
|---|---|---|
| 初期画像 | プロンプト・seed → 元の部屋画像 | local_room, local_runtime, local_flux_worker |
| 観測と分割 | 初期画像 → 物体ID、元マスク、有効マスク、遮蔽証拠 | image_room, visible_inventory, instance_segmentation, mask_repair |
| 関係・復元 | 全IDと画像 → 支持・取り付け仮説、物体メッシュ | scene_relations, relation_transport, asset_worker |
| 共同配置 | 深度・マスク・メッシュ → 部屋、姿勢、接点、再投影監査 | room_calibration, front_alignment, multicontact_grounding, attachment_placement |
| 凍結引継ぎ | 統合メッシュ → scene_mesh.glb、mesh_geometry.npz、layout.json | scene_policy, worldgs3.pipeline |
| カメラ | 同じ配置・形状 → cameras.json | object_cameras, reference_cameras, camera_expansion |
| 共有教師 | 元UV・初期画像・共有表面 → shared_surface.npz、dataset.json、RGB・深度・valid・faces | coherent_reference, observed_detail_v2, shared_generation |
| GS | 表面点と教師 → 学習状態、scene.ply | adaptive_surface_v2, train_surface_v2 |
| Unity・表示 | 内部PLY・カメラ → scene_unity.ply、cameras_unity.json、HTML | unity_export, camera_review |

ファイル名の詳細なパスと役割は上の各分類ページに掲載しています。中心をメッシュ表面アンカーに固定し、制限した共分散・不透明度・RGBを学習する方針も維持しています。

## 設定と外部依存

- `local_config.py`：利用者の既定プロンプト・出力先・設定。
- `worldgs3/defaults.py`：内部CLIの既定値。通常は変更不要。
- `local_environment.json`：モデル用Python、SAM3/SAM3D/ComfyUI、Blender、外部ソースの場所。
- `presets.json`：`--case`の評価用プロンプト。
- `export_manifest.json`：実行時のコードハッシュ検証。
- `dependency_manifest.json`：標準経路と比較用コードの依存境界。
- `reorganization.json`：移動先、共通関数の出典、保管原本のSHA-256。
- `repository_manifest.json`：公開対象ファイルのハッシュ。
- `environment/`：実測OS・GPU・パッケージ、検証記録。4環境を一つへ一括インストールする指定ではない。
- `backends/workflows/`：ローカルComfyUIワークフロー。モデル本体と重みは外部依存。
- `runs/`：生成結果。`checks/`：Ubuntu上の検証記録。どちらも配布用プログラムから分離。

内部座標はOpenCVのY下向き、UnityはY上向きです。位置・回転・SH・カメラを同じ座標変換で出力します。座標変換済みPLYを二重変換しないでください。

実行例と環境は[README](../README.md)、今回の確認範囲は[整理内容](reorganization_ja.md)を参照してください。回帰テストや共有観測の成立は、全視点の形状・配置・写真品質を保証するものではありません。

[復元前の重複・微小マスク修正](reconstruction_preflight_ja.md)を通常生成と再復元に追加しています。

[小領域の位置観測と形状推定の分離](small_source_alignment_ja.md)を配置工程に追加しています。
