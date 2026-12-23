# 比較用・旧経路

通常生成はルートの `run_local.py` だけを使用します。このディレクトリは比較・過去手法の保管先であり、標準経路の代替ではありません。

- `evaluate_generality.py`：固定条件の複数部屋評価。`python3 -m experiments.evaluate_generality --help`
- `generality_metrics.py`：保留した合成視点の指標。
- `legacy/worldgs/`：旧生成・旧GS学習・独立教師比較・採否レビュー。元のパッケージ依存を新しい場所へ明示的に更新しています。
- `../archive/before_entrypoint_cleanup.zip`：変更前の原本。

現行処理と共通の関数は `worldgs/` に分離しました。旧モジュールは通常生成の入口にしません。比較用コードは回帰テストとimport確認の対象ですが、全旧方式のモデル本生成を再実行したという意味ではありません。
