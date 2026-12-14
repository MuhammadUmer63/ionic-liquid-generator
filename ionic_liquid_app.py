
import os
import sys
import json
import subprocess
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

GENERATOR_SCRIPT = os.path.join(
    BASE_DIR, "generate_ionic_liquids.py"
)

RANGE_PATH = os.path.join(
    BASE_DIR, "cfm_data", "cfm_property_ranges.json"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "generated_ionic_liquids"
)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR, "generated_ionic_liquids.csv"
)

LOG_PROPERTIES = [
    "structured-viscosity",
    "electrical_conductivity",
    "equilibrium_pressure",
    "heat-capacity-1"
]

SMALL_FLOAT_PROPERTIES = [
    "Isobaric Coefficient"
]

PROPERTY_ORDER = [
    "structured-viscosity",
    "electrical_conductivity",
    "equilibrium_pressure",
    "equilibrium_temperature",
    "normal_melting_temperature",
    "IL-melting-point-1",
    "surface_tension",
    "heat-capacity-1",
    "Isobaric Coefficient",
    "heat_capacity_at_vapor_saturation_pressure",
    "specific density",
    "refractive_index",
    "thermal-conductivity-1",
    "speed_of_sound"
]


# ============================================================
# 2. LOAD PROPERTY RANGES
# ============================================================

@st.cache_data
def load_resources():

    with open(RANGE_PATH, "r") as file:
        property_ranges = json.load(file)

    return property_ranges


# ============================================================
# 3. STREAMLIT PAGE
# ============================================================

st.set_page_config(
    page_title="Conditional Ionic Liquid Generator",
    page_icon="🧪",
    layout="wide"
)

st.title("Conditional Ionic Liquid Generator")

st.write(
    "Select one or more properties to condition "
    "the generation of new ionic liquids."
)

try:

    property_ranges = load_resources()

except Exception as e:

    st.error(f"Could not load property ranges: {e}")
    st.stop()


# ============================================================
# 4. PROPERTY SLIDERS
# ============================================================

st.subheader("Property Conditions")

conditions = {}

columns = st.columns(2)

for i, property_name in enumerate(PROPERTY_ORDER):

    if property_name not in property_ranges:

        st.warning(
            f"Missing property range: {property_name}"
        )
        continue

    property_range = property_ranges[property_name]

    lower = float(property_range["min"])
    upper = float(property_range["max"])
    default = float(property_range["default"])

    if not all(np.isfinite([lower, upper, default])):

        st.warning(
            f"Invalid numerical range for {property_name}"
        )
        continue

    if lower >= upper:

        st.warning(
            f"Invalid slider range for {property_name}"
        )
        continue

    default = min(max(default, lower), upper)

    with columns[i % 2]:

        enabled = st.checkbox(
            f"Condition on {property_name}",
            value=(property_name == "equilibrium_temperature"),
            key=f"enable_{i}"
        )

        slider_arguments = {
            "min_value": lower,
            "max_value": upper,
            "value": default,
            "disabled": not enabled,
            "key": f"slider_{i}"
        }

        if property_name in LOG_PROPERTIES:

            slider_arguments["step"] = max(
                (upper - lower) / 100000,
                1e-12
            )

            slider_arguments["format"] = "%.2e"

        elif property_name in SMALL_FLOAT_PROPERTIES:

            slider_arguments["step"] = max(
                (upper - lower) / 10000,
                1e-12
            )

            slider_arguments["format"] = "%.2e"

        else:

            slider_arguments["step"] = max(
                (upper - lower) / 1000,
                1e-6
            )

        slider_value = st.slider(
            property_name,
            **slider_arguments
        )

        if enabled:

            conditions[property_name] = float(
                slider_value
            )


# ============================================================
# 5. GENERATION SETTINGS
# ============================================================

st.divider()

st.subheader("Generation Settings")

col1, col2, col3 = st.columns(3)

with col1:

    n_samples = st.number_input(
        "Number of IL samples",
        min_value=1,
        max_value=1000,
        value=100,
        step=10
    )

with col2:

    integration_steps = st.number_input(
        "Integration steps",
        min_value=10,
        max_value=300,
        value=100,
        step=10
    )

with col3:

    seed = st.number_input(
        "Random seed",
        min_value=0,
        max_value=999999,
        value=42
    )


# ============================================================
# 6. DISPLAY SELECTED CONDITIONS
# ============================================================

st.subheader("Selected Conditions")

if conditions:

    st.dataframe(
        pd.DataFrame(
            list(conditions.items()),
            columns=["Property", "Requested Value"]
        ),
        width="stretch"
    )

else:

    st.info(
        "No conditions selected. Enable at least one property."
    )


# ============================================================
# 7. GENERATE IONIC LIQUIDS
# ============================================================

if st.button(
    "Generate Ionic Liquids",
    type="primary",
    disabled=(len(conditions) == 0)
):

    if not os.path.isfile(GENERATOR_SCRIPT):

        st.error(
            "Generator script not found: "
            f"{GENERATOR_SCRIPT}"
        )

        st.stop()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    environment = os.environ.copy()

    environment["IL_CONDITIONS_JSON"] = json.dumps(
        conditions
    )

    environment["IL_N_SAMPLES"] = str(
        int(n_samples)
    )

    environment["IL_INTEGRATION_STEPS"] = str(
        int(integration_steps)
    )

    environment["IL_SEED"] = str(
        int(seed)
    )

    st.info(
        "Generating ionic liquids. Please wait..."
    )

    try:

        result = subprocess.run(
            [
                sys.executable,
                GENERATOR_SCRIPT
            ],
            cwd=BASE_DIR,
            env=environment,
            capture_output=True,
            text=True
        )

        if result.stdout:

            with st.expander("Generation log"):

                st.text(result.stdout)

        if result.returncode != 0:

            st.error("Generation failed.")

            with st.expander(
                "Error details",
                expanded=True
            ):

                st.code(result.stderr)

        elif os.path.exists(OUTPUT_CSV):

            st.success("Generation completed.")

            generated = pd.read_csv(OUTPUT_CSV)

            st.write(
                f"Generated samples: {len(generated)}"
            )

            st.dataframe(
                generated,
                width="stretch"
            )

            with open(OUTPUT_CSV, "rb") as file:

                st.download_button(
                    label="Download Generated ILs CSV",
                    data=file,
                    file_name="generated_ionic_liquids.csv",
                    mime="text/csv"
                )

            latent_path = os.path.join(
                OUTPUT_DIR,
                "generated_latents.npy"
            )

            if os.path.exists(latent_path):

                latents = np.load(latent_path)

                st.success(
                    f"Latent vectors saved: {latents.shape}"
                )

        else:

            st.error(
                "Generator finished, but the output CSV "
                "was not found."
            )

    except Exception as e:

        st.error(f"Execution error: {e}")
