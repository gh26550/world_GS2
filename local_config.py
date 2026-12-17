"""通常は PROMPT と OUTPUT を変更して python3 run_local.py を実行します。"""
PROMPT = 'Create one photorealistic contemporary dining room with one rectangular dining table, exactly four separate dining chairs around it, one low sideboard, one pendant light above the table, and one large window. Light ceramic tile flooring, muted teal painted walls and dark wood furniture. A wide-angle doorway photograph showing most of the room except behind the camera.'
OUTPUT = 'runs/local_scene_001'
SETTINGS = {'seed': 22031, 'size': 512, 'teachers': 200, 'camera_budget': 480, 'steps': 4000, 'max_points': 400000, 'spacing': 0.015, 'sigma_factor': 0.65, 'opacity': 0.95}
