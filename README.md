# world_GS2

**プログラムの説明： [現行190ファイルの役割・主要関数・生成フロー](docs/program_files_ja.md)**

プロンプトから部屋の初期参照画像を生成し、画像の物体分割・メッシュ復元・共同配置調整を経て、共通シーンの観測から3DGSを学習する研究用実装です。旧リポジトリの履歴を引き継がず、現行の実行コードをルートに配置した独立リポジトリです。

## 含むもの

- `worldgs/`：初期画像の解析、SAM3分割、SAM3D連携、配置・遮蔽・干渉・接地調整。
- `worldgs3/`：外観提案、共有シーン構築、共通シーンからの教師取得、GS学習、HTML、Unity出力。
- `tests/`：270件のCPUテスト。視覚品質やプロンプト遵守を保証するものではありません。
- `environment/`：実測した4環境のPython・パッケージ情報、GPU/CUDA、バックエンド情報。
- `examples/hotel_multicontact_20261216/`：全200視点HTML・画像、Unityカメラと座標検証記録。

モデル重み、Hugging Face/GitHub認証情報、外部モデルのソースツリー、GSチェックポイントと約99MBのPLYは含めません。モデルは公式配布元から取得し、利用条件とアクセス権を確認してください。外部バックエンドの一部はローカルコピーでGitコミット不明のため、完全に同一の新規環境構築は未検証です。

## 検証済みPC環境

| 項目 | 実測値 |
|---|---|
| OS | Windows上のWSL2 / Ubuntu 22.04、Linux 6.6.87.2 |
| GPU | NVIDIA GeForce RTX 5070 Ti、約16GB VRAM |
| CUDA Toolkit | 12.9（nvcc 12.9.86） |
| PyTorch | 2.7.1+cu128（Toolkitとは別のバージョン） |
| GS | gsplat 1.6.0、CUDA architecture 12.0 |
| メイン環境 | Python 3.10.21 |
| SAM3 / SAM3D / ComfyUI | Python 3.12.14 / 3.11.0 / 3.12.14 |
| Blender | 現在の設定では5.1.2 |

依存一覧は**動作中環境の記録**です。4環境を一つにまとめてインストールしないでください。独自ビルドのパッケージもあり、一覧への一括`pip install`だけで再構築できるとは限りません。`setup_models.py`も既存のベース環境を前提にしています。

## 使用モデルと外部依存

- 画像生成：FLUX.2-klein-base-9b-fp8、ComfyUIのローカル実行。
- 画像解析・計画：Qwen/Qwen3.5-4B。
- 分割：SAM3、物体復元：SAM 3D Objects、深度：Depth Anything 3。
- 外部配置：`local_environment.json`で各Python、バックエンド、Blenderの場所を指定。
- `backends/workflows/`にローカル生成で使用するワークフロー定義を保存。

外部ソースとモデルキャッシュは自動的に同梱されません。`environment/backends.json`の取得元・既知コミットと、`setup_backend.py`のモデル定義を参照してください。

## 既存PCでの実行

このリポジトリは当初 `/home/dpc7/world 3DGS_frozen_20261209` から抽出し、現在は `/home/dpc7/world_GS2-main` の実装（`world_GS2_20261222_relation_contract_v2`）に同期しています。新しいフォルダで使うときは `git clone https://github.com/gh26550/world_GS2.git "$HOME/world_GS2"` として取得し、`local_environment.json` の `linux_export_root` を新フォルダへ変更してください。共有バックエンドと各Python環境の場所も確認してください。Python環境のパスに空白を入れないでください（CUDA拡張のリンク対策）。

```bash
cd "$HOME/world_GS2"
python3 run_local.py --doctor
python3 run_local.py \
  --prompt 'A photorealistic modern hotel guest room with a queen bed, two bedside tables, a writing desk, one armchair, and a large window. Soft daylight and warm neutral materials. Wide-angle view from the doorway showing the bed, desk, and seating area.' \
  --output runs/hotel_new_001
```

同一条件で中断箇所から再開するときだけ、同じコマンドに`--resume`を付けます。新しいプロンプトには新しい出力先を指定します。`config.py`と`local_config.py`の既定プロンプトは異なるため、上記のように明示すると確実です。

```bash
# CPUテスト（モデル重みのロード・画像生成・GPU本学習は含まない）
~/.venvs/world-gs2-models/bin/python -m unittest discover -s tests -v

# 完了済み結果のUnity出力を更新（再学習不要）
~/.venvs/world-gs2-models/bin/python -m worldgs3.unity_export runs/hotel_new_001
~/.venvs/world-gs2-models/bin/python -m worldgs3.camera_review runs/hotel_new_001
```

## 生成フロー

1. 入力プロンプトから部屋全体の初期参照画像を作成。
2. 物体一覧・マスク・遮蔽関係を推定し、SAM3Dで物体メッシュを復元。
3. 元画像への再投影、支持・干渉、床法線、複数接点を使って共同配置を調整。
4. メッシュを基準にカメラと外観提案を作り、共有シーンへ統合。
5. **一つの固定された共有シーン**から200視点の教師を取得。独立生成画像をそのまま同一空間の観測とみなさない。
6. メッシュ上にGaussianを配置し、既定のsurface v2では中心・姿勢を固定し接線方向サイズ・不透明度・RGBを最適化。
7. 学習座標の`scene.ply`、Unity座標の`scene_unity.ply`、200カメラ、比較HTMLを保存。

単眼から推測した背面・寸法・接点には不確かさがあります。初期構図を保つ制約と物理調整が競合する場合もあり、浮き・干渉・外観のぼけが全て解決した実装ではありません。通常のGSは照明を焼き込んだ外観で、UnityライトによるPBR再照明には対応していません。

## Unityの座標規則

内部のY下向きをUnity用に`(x,y,z) → (x,-y,z)`へ変換します。Gaussianの回転・共分散、法線、SH、カメラ姿勢にも同じ規則を適用します。通常PLYとUnity用PLYを混同しないでください。

1. 新しい`scene_unity.ply`からGaussianアセットを再作成。
2. モデルと親のTransformは位置0・回転0・スケール1。
3. 出力された`WorldGSCameraImport.cs`、`WorldGSCameraIntrinsics.cs`、`cameras_unity.json`をUnityへ追加し、カメラを作成。
4. HTMLと同じIDのカメラを一つ有効にして比較。

数値検証：40万Gaussian・200カメラで投影位置の最大差は約2.1e-10画素。Unity実機で全視点を自動検証した結果ではありません。

## HTMLの開き方

GitHubはHTMLをそのまま実行しません。リポジトリをダウンロードして `examples/hotel_multicontact_20261216/camera_review.html` を開いてください。画像フォルダを隣に保持します。「選択カメラから見る」で配置図と画像の左右を比較できます。PLYと統合メッシュはこの例には同梱していません。

## 整理範囲

旧リポジトリのGit履歴、過去の実験記録、日付付き修正報告、評価実行専用の古い入口を含めていません。`worldgs` と `worldgs3` は現行処理で連携する内部パッケージで、フォルダ名の数字は別の旧版を同梱する意味ではありません。現行入口・テスト・ワーカー呼び出しから辿る依存モジュールを保持し、`dependency_manifest.json` に採用理由を記録しています。互換分岐を持つ依存モジュールは、生成手法を変えないため中身を改変していません。

## カメラ候補不足への対応

全体用96視点は割り当て目標です。部屋の寸法によって不足した場合は、得られた候補を保持し、物体別・関係別・安全な拡張候補へ進みます。位置安全判定と教師枚数目標は維持します。`camera_planning.json` に候補数・部屋寸法・警告を保存します。部屋形状推定が正しいことや画像の有効性を、カメラ候補数だけで保証しません。

## 中断後の再開

`--resume`で固定済み参照スナップショットがある場合、要求・初期画像・メッシュ・下流の参照ハッシュを照合し、同じメッシュを再利用します。マスク修正・復元・配置調整をやり直しません。形状変更検査は維持し、不一致を上書きして続行しません。新しい初期画像やメッシュで作り直す場合は別の出力先を使ってください。

## 部屋境界の推定（最新版）

[可視点群と初期構図に基づく修正](docs/room_enclosure_v3.md)を実装しました。旧版との形状混在を防ぐため、この修正で作り直すときは新しい出力先を使ってください。

## 画像からの仮配置と実メッシュの検査

画像由来の初期プランでは、仮寸法のAABB衝突を完成配置の判定に使いません。数値・ID・支持構造・元要求の検査を行い、画像への再投影後に実メッシュの支持・干渉処理へ渡します。画像を使わない従来の計画経路と、後段の物理検査は維持しています。


## Source-image relations and mesh-only replay

Geometry pipeline v20 keeps observed component masks in shared reconstruction units, distinguishes attachment from support, and applies bounded source-mask/mesh feedback. See [the method and mesh-only command](docs/source_relation_mesh.md). Existing v19 outputs need a fresh generation directory.
