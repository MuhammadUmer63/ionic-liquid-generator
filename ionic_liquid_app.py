import os
import json
import subprocess
import joblib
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

SCALER_PATH = os.path.join(
    BASE_DIR, "cfm_data", "cfm_property_scaler.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR, "cfm_data", "cfm_training_data.npz"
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
# 2. LOAD TRAINING DATA AND SCALER
# ============================================================

@st.cache_resource
def load_resources():

    scaler = joblib.load(SCALER_PATH)

    data = np.load(DATA_PATH)

    train_conditions = data["train_conditions"]

    # Reverse StandardScaler
    original_values = scaler.inverse_transform(
        train_conditions
    )

    # Reverse log10 transformation
    for i, name in enumerate(PROPERTY_ORDER):

        if name in LOG_PROPERTIES:
            original_values[:, i] = (
                10 ** original_values[:, i]
            )

    return original_values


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

    training_values = load_resources()

except Exception as e:

    st.error(f"Could not load training data: {e}")
    st.stop()


# ============================================================
# 4. PROPERTY SLIDERS
# ============================================================

st.subheader("Property Conditions")

conditions = {}

columns = st.columns(2)

for i, property_name in enumerate(PROPERTY_ORDER):

    values = training_values[:, i]

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        st.warning(
            f"Cannot create slider for {property_name}: "
            "no finite training values found."
        )
        continue

    lower = float(np.percentile(values, 1))
    upper = float(np.percentile(values, 99))
    default = float(np.median(values))

    if not lower < upper:
        st.warning(
            f"Cannot create slider for {property_name}: "
            "training values have no usable range."
        )
        continue

    with columns[i % 2]:

        enabled = st.checkbox(
            f"Condition on {property_name}",
            value=(property_name == "equilibrium_temperature"),
            key=f"enable_{i}"
        )

        slider_arguments = {
            "min_value": float(lower),
            "max_value": float(upper),
            "value": float(min(max(default, lower), upper)),
            "disabled": not enabled,
            "key": f"slider_{i}_fmt"
        }

        if property_name in LOG_PROPERTIES:
            slider_arguments["step"] = float((upper - lower) / 100000)
            slider_arguments["format"] = "%.2e"
        elif property_name in SMALL_FLOAT_PROPERTIES:
            slider_arguments["step"] = float(max((upper - lower) / 10000, 1e-7))
            slider_arguments["format"] = "%.2e"

        slider_value = st.slider(
            property_name,
            **slider_arguments
        )

        if enabled:
            conditions[property_name] = float(slider_value)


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

    st.info("Generating ionic liquids. Please wait...")

    try:

        result = subprocess.run(
            [
                os.path.join(
                    BASE_DIR, ".venv", "bin", "python"
                ),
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

            with st.expander("Error details", expanded=True):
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