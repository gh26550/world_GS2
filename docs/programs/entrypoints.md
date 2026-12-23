# 統一実行入口と利用者設定

[全体説明へ戻る](../program_files_ja.md)

## `local_config.py`

[ソースを開く](../../local_config.py)

run_local.pyの既定プロンプト、出力先、200教師・480候補・4000ステップなどを定義する。

## `run_local.py`

[ソースを開く](../../run_local.py)

利用者向けの統一実行入口。通常生成、WindowsからのWSL起動、診断、テスト、保守・検証処理を振り分ける。

**主要な定義**：`verify_export`、`main`。
