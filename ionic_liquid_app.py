
import os
import sys
import json
import subprocess
import numpy as np
import pandas as pd
import streamlit as st
import shutil

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.realpath(__file__))

CFM_DATA_DIR = os.path.join(BASE_DIR, "cfm_data")

GENERATOR_SCRIPT = os.path.join(
    BASE_DIR, "generate_ionic_liquids.py"
)

RANGE_PATH = os.path.join(
    CFM_DATA_DIR, "cfm_property_ranges.json"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "generated_ionic_liquids"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR, "generated_ionic_liquids.csv"
)

LATENT_PATH = os.path.join(
    OUTPUT_DIR, "generated_latents.npy"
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

    if not os.path.isfile(RANGE_PATH):
        raise FileNotFoundError(
            f"Property ranges file not found: {RANGE_PATH}"
        )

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
    "Generate new ionic liquids by specifying one or more "
    "desired physical and chemical properties."
)

try:
    property_ranges = load_resources()
    st.success("Property ranges loaded successfully.")

except Exception as e:
    st.error(f"Could not load property ranges: {e}")
    st.stop()


# ============================================================
# 4. PROPERTY SLIDERS
# ============================================================

st.subheader("Property Conditions")

st.caption(
    "Enable the properties you want to use as generation "
    "conditions. You can select one or multiple properties."
)

conditions = {}

columns = st.columns(2)

for i, property_name in enumerate(PROPERTY_ORDER):

    if property_name not in property_ranges:
        st.warning(f"Missing property range: {property_name}")
        continue

    property_range = property_ranges[property_name]

    try:
        lower_value = property_range.get(
            "min", property_range.get("minimum")
        )

        upper_value = property_range.get(
            "max", property_range.get("maximum")
        )

        default_value = property_range.get(
            "default",
            property_range.get(
                "median", property_range.get("mean")
            )
        )

        if lower_value is None or upper_value is None:
            raise ValueError(
                "Minimum or maximum value is missing."
            )

        lower = float(lower_value)
        upper = float(upper_value)

        if default_value is None:
            default = (lower + upper) / 2
        else:
            default = float(default_value)

        if not np.all(np.isfinite([lower, upper, default])):
            raise ValueError("Non-finite numerical values.")

        if lower >= upper:
            raise ValueError(
                "Minimum must be smaller than maximum."
            )

        default = min(max(default, lower), upper)

    except Exception as e:
        st.warning(
            f"Invalid range for {property_name}: {e}"
        )
        continue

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
# 7. GENERATION FUNCTION
# ============================================================

def find_generated_csv():

    possible_paths = [
        OUTPUT_CSV,
        os.path.join(BASE_DIR, "generated_ionic_liquids.csv"),
        os.path.join(
            BASE_DIR,
            "generated_ionic_liquids",
            "generated_ionic_liquids.csv"
        )
    ]

    for path in possible_paths:

        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return path

    return None


# ============================================================
# 8. GENERATE IONIC LIQUIDS
# ============================================================

if st.button(
    "Generate Ionic Liquids",
    type="primary",
    disabled=(len(conditions) == 0)
):

    if not os.path.isfile(GENERATOR_SCRIPT):

        st.error(
            f"Generation script not found: {GENERATOR_SCRIPT}"
        )

        st.stop()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Remove previous output files.
    for old_file in [OUTPUT_CSV, LATENT_PATH]:

        if os.path.isfile(old_file):
            os.remove(old_file)

    # Prepare environment variables.
    environment = os.environ.copy()

    environment["IL_CONDITIONS_JSON"] = json.dumps(conditions)
    environment["IL_N_SAMPLES"] = str(int(n_samples))
    environment["IL_INTEGRATION_STEPS"] = str(
        int(integration_steps)
    )
    environment["IL_SEED"] = str(int(seed))

    environment["IL_OUTPUT_DIR"] = OUTPUT_DIR
    environment["IL_OUTPUT_CSV"] = OUTPUT_CSV
    environment["IL_OUTPUT_LATENTS"] = LATENT_PATH

    st.info("Generating new ionic liquids. Please wait...")

    try:

        with st.spinner("Running conditional generation..."):

            result = subprocess.run(
                [
                    sys.executable,
                    GENERATOR_SCRIPT
                ],
                cwd=BASE_DIR,
                env=environment,
                capture_output=True,
                text=True,
                timeout=3600
            )

        # --------------------------------------------
        # DISPLAY LOGS
        # --------------------------------------------

        if result.stdout:

            with st.expander(
                "Generation log",
                expanded=True
            ):

                st.code(result.stdout, language="text")

        if result.stderr:

            with st.expander("Execution messages"):

                st.code(result.stderr, language="text")

        # --------------------------------------------
        # CHECK GENERATION STATUS
        # --------------------------------------------

        if result.returncode != 0:

            st.error("Generation failed.")

            st.code(
                result.stderr or result.stdout,
                language="text"
            )

        else:

            found_csv = find_generated_csv()

            if found_csv is None:

                st.error(
                    "Generation process finished, but no output "
                    "CSV was created."
                )

                st.write("Expected CSV location:")
                st.code(OUTPUT_CSV)

                st.write("Generation script location:")
                st.code(GENERATOR_SCRIPT)

                st.warning(
                    "The generation script must explicitly save "
                    "the generated DataFrame to the expected CSV path."
                )

            else:

                # Copy CSV to standard output directory if needed.
                if os.path.abspath(found_csv) != os.path.abspath(
                    OUTPUT_CSV
                ):

                    shutil.copy2(found_csv, OUTPUT_CSV)

                # ------------------------------------
                # LOAD AND DISPLAY GENERATED RESULTS
                # ------------------------------------

                generated = pd.read_csv(OUTPUT_CSV)

                if generated.empty:

                    st.warning(
                        "The CSV exists, but it contains no generated rows."
                    )

                else:

                    st.success(
                        "New ionic liquids generated successfully!"
                    )

                    st.metric(
                        "Generated ionic liquids",
                        len(generated)
                    )

                    st.subheader("Generated Ionic Liquids")

                    st.dataframe(
                        generated,
                        width="stretch",
                        height=500
                    )

                    # --------------------------------
                    # DOWNLOAD CSV
                    # --------------------------------

                    csv_data = generated.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Generated ILs CSV",
                        data=csv_data,
                        file_name="generated_ionic_liquids.csv",
                        mime="text/csv"
                    )

                # ------------------------------------
                # DISPLAY LATENT VECTORS
                # ------------------------------------

                if os.path.isfile(LATENT_PATH):

                    latents = np.load(LATENT_PATH)

                    st.success(
                        f"Latent vectors saved successfully: "
                        f"{latents.shape}"
                    )

    except subprocess.TimeoutExpired:

        st.error(
            "Generation timed out after one hour."
        )

    except Exception as e:

        st.error(
            f"Execution error: {str(e)}"
        )
