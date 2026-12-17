"""Static review: no server dependencies, always available during a run."""
import html,json
from pathlib import Path

def update(out):
    out=Path(out);p=out/'dataset.json';data=json.loads(p.read_text()) if p.exists() else dict(frames=[])
    index=out/'render_index.json'
    if index.exists():data=json.loads(index.read_text())
    rows=[]
    for f in data['frames']:
        def im(key):
            value=f.get(key);return '<a href="'+html.escape(value)+'"><img loading="lazy" src="'+html.escape(value)+'"></a>' if value else ''
        rows.append('<tr><td>'+html.escape(f['id'])+'</td><td>'+im('guide')+'</td><td>'+im('file_path')+'</td><td>'+im('mask_preview')+'</td><td>'+im('render')+'</td></tr>')
    shared=json.loads(p.read_text()).get('policy')=='immutable_shared_surface_v1' if p.exists() else False
    stats=out/'training.json';record='<pre>'+html.escape(stats.read_text())+'</pre>' if stats.exists() else '<p>画像収集または学習中。ページを更新してください。</p>'
    (out/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>WorldGS 3 review</title><style>body{font-family:sans-serif;margin:24px;background:#eee}table{width:100%;table-layout:fixed}td{vertical-align:top}img{width:100%}pre{white-space:pre-wrap}</style><h1>WorldGS 3 / 外観制限解除</h1><p>メッシュ形状固定。教師の意味領域・confidence・深度一致による除外なし。全教師と初期参照を同じ重みで学習。教師画像の配置一致は保証されません。白いmaskはメッシュに対応する画素です。</p><p><a href="scene_mesh.glb">統合メッシュ</a> / <a href="scene_unity.ply">Unity用GS（学習完了後）</a></p><table><tr><th>カメラ</th><th>概形ガイド</th><th>教師RGB</th><th>幾何有効領域</th><th>学習後GS</th></tr>'+''.join(rows)+'</table>'+record,encoding='utf-8')

    if shared:
        page=out/'review.html'
        text=page.read_text().replace('WorldGS 3 / 外観制限解除','WorldGS / 共有シーンからの200観測').replace('メッシュ形状固定。教師の意味領域・confidence・深度一致による除外なし。全教師と初期参照を同じ重みで学習。教師画像の配置一致は保証されません。白いmaskはメッシュに対応する画素です。','全教師は同一の固定メッシュと共有表面色から描画しています。生成AIの画像は外観候補であり、直接の教師ではありません。初期カメラの教師も共有シーンの描画です。共有空間の観測であることと、初期画像への形状精度や写真らしさは別に評価します。')
        page.write_text(text,encoding='utf-8')

    from .camera_review import build
    if (out/'layout.json').exists():build(out)
