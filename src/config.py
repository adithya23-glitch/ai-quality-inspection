"""Central configuration for the AI quality inspection project.

Everything that might change between experiments — defect classes, severity
weights, thresholds, paths — lives here so the rest of the code never needs
editing when the setup changes.
"""

# Defect classes the detector is trained on. These match the public FDM
# failure dataset (see README). Add "warping" / "layer_shift" here (with
# severity weights below) once self-collected data for them exists.
CLASSES = [
    "blobs",
    "cracks",
    "over-extrusion",
    "spaghetti",
    "stringing",
    "under-extrusion",
]

# Severity weight per defect class: how many points a fully-confident
# detection of this class deducts from the 0-100 quality score.
# Rationale: spaghetti means the print failed outright; cracks and
# under-extrusion weaken the part; over-extrusion and blobs are mostly
# cosmetic; stringing is easily cleaned up.
SEVERITY = {
    "spaghetti": 60,
    "cracks": 35,
    "under-extrusion": 30,
    "over-extrusion": 20,
    "blobs": 15,
    "stringing": 10,
    # Reserved for self-collected classes (not in the public dataset):
    "warping": 35,
    "layer_shift": 40,
}

# Weight used for any class not listed above.
DEFAULT_SEVERITY = 20

# A part PASSes when its quality score is at least this value.
# Tune on the validation set and report how the value was chosen.
PASS_THRESHOLD = 70.0

# Minimum detection confidence kept during inference.
CONFIDENCE_THRESHOLD = 0.35

# Default pretrained model to fine-tune from.
BASE_MODEL = "yolov8n.pt"

# Where annotated inspection images are written.
OUTPUT_DIR = "outputs"
