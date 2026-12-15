import os
# ================================================================
# 1. CONFIGURATION
# ================================================================

BASE_DIR = os.path.dirname(os.path.realpath(__file__))

CFM_DATA_DIR = os.path.join(
    BASE_DIR,
    "cfm_data"
)

GENERATOR_SCRIPT = os.path.join(
    BASE_DIR,
    "generate_ionic_liquids.py"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "generated_ionic_liquids"
)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "generated_ionic_liquids.csv"
)

LATENT_PATH = os.path.join(
    OUTPUT_DIR,
    "generated_latents.npy"
)

RANGE_PATH = os.path.join(
    CFM_DATA_DIR,
    "cfm_property_ranges.json"
)

PYTHON_EXECUTABLE = sys.executable

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)
