# 保守・検証用の内部ツール

ここにあるPythonは `run_local.py --action ...` から呼びます。

| ファイル | action | 用途 |
|---|---|---|
| setup_backend.py | setup-backend | 外部モデルの確認・取得 |
| setup_models.py | setup-models | モデル用環境の準備 |
| download_models.py | download-models | モデルの取得 |
| regenerate_mesh.py | rebuild-mesh | 同じ初期画像のメッシュ再構築 |
| verify_shared_scene.py | verify-result | 完成教師の全視点再描画検証 |

例：`python3 run_local.py --action rebuild-mesh --source-scaffold runs/元_proposals_scaffold --output runs/新メッシュ`
