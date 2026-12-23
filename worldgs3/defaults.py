"""World 3DGS 3: edit PROMPT, then python3 generate_scene.py."""
PROMPT = 'A photorealistic contemporary hotel twin room with exactly two single beds side by side, a bedside table between them, a wooden writing desk, an upholstered armchair beside a large window, white bedding, navy blue accents, warm beige plaster walls and light oak flooring. Soft natural daylight. Wide-angle view from the doorway showing all main furniture.'
OUTPUT = 'runs/scene_001'
SEED = 11010
SIZE = 512
TEACHERS = 200  # Includes the initial reference; 199 newly generated views.
CAMERA_BUDGET = 480
STEPS = 4000
MAX_POINTS = 400000  # Explicit sampling budget; zero uses density alone.
SURFACE_SPACING = 0.015  # metres in the inferred scene, not metric ground truth.
SIGMA_FACTOR = 0.65
OPACITY = 0.95
TEACHER_STEPS = 20
TEACHER_DENOISE = 0.9  # Target-camera latent + shuffled source-material atlas.
PLANNER_MODEL = 'Qwen/Qwen3.5-4B'
