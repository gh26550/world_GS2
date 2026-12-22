# Unityスクリプト・HTML・テスト入力

[全体説明へ戻る](../program_files_ja.md)

以下は実際のソースから抽出した関数・クラスと、その役割です。関数一覧はファイル直下の定義を示し、内部の補助関数・クラスメソッドは省略しています。

## `worldgs/camera_review_template.html`

[ソースを開く](../../worldgs/camera_review_template.html)

カメラ配置と視点別画像を閲覧するHTMLテンプレート。生成器がデータを埋め込んで出力する。

## `worldgs3/WorldGSCameraImport.cs`

[ソースを開く](../../worldgs3/WorldGSCameraImport.cs)

Unity Editorでcameras_unity.jsonを読み込み、出力済みのUnity座標・回転でカメラを作成する。PLYと同じ変換契約を使う。

## `worldgs3/WorldGSCameraIntrinsics.cs`

[ソースを開く](../../worldgs3/WorldGSCameraIntrinsics.cs)

Unityカメラへ焦点距離・主点を含む内部行列を適用する。通常の画角指定だけで起きる投影ずれを防ぐ。

## `worldgs3/camera_review_template.html`

[ソースを開く](../../worldgs3/camera_review_template.html)

カメラ配置と視点別画像を閲覧するHTMLテンプレート。生成器がデータを埋め込んで出力する。
