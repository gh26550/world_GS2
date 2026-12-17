"""Offline camera-position and teacher-image explorer; no CDN or server required."""
import json
from pathlib import Path


def build(out):
    out=Path(out)
    dataset=json.loads((out/'dataset.json').read_text())
    frames=json.loads((out/'render_index.json').read_text())['frames'] if (out/'render_index.json').exists() else dataset['frames']
    layout=json.loads((out/'layout.json').read_text())
    data=dict(frames=frames,shapes=layout['shapes'],width=dataset['width'],height=dataset['height'])
    template=Path(__file__).with_name('camera_review_template.html').read_text(encoding='utf-8')
    encoded=json.dumps(data,ensure_ascii=False).replace('<',r'\u003c')
    (out/'camera_review.html').write_text(template.replace('__CAMERA_DATA__',encoded),encoding='utf-8')
    return out/'camera_review.html'

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('output');print(build(p.parse_args().output))
