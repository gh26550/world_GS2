"""Shared production helper; implementation moved unchanged from worldgs/mesh_pipeline.py."""
from PIL import Image

def make_contact(folder, frames, name):
    from PIL import ImageDraw
    rows = (len(frames)+3)//4
    canvas = Image.new('RGB', (4*240, rows*168), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, frame in enumerate(frames):
        x, y = i % 4*240, i//4*168
        canvas.paste(Image.open(folder/frame['file_path']).resize((240, 144)), (x, y))
        draw.text((x+4, y+146), f'{i}: {frame.get("target", "camera")}', fill='black')
    canvas.save(folder/name)
