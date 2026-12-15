import json
import os
import sys
import numpy as np
import pandas as pd


def load_env_config() -> dict:
    base_dir = os.path.dirname(os.path.realpath(__file__))
    default_out_dir = os.path.join(base_dir, "generated_ionic_liquids")

    raw_conditions = os.environ.get("IL_CONDITIONS_JSON", "{}")
    try:
        conditions = json.loads(raw_conditions) if raw_conditions else {}
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid IL_CONDITIONS_JSON: {exc}") from exc

    n_samples = int(os.environ.get("IL_N_SAMPLES", "100"))
    integration_steps = int(os.environ.get("IL_INTEGRATION_STEPS", "100"))
    seed = int(os.environ.get("IL_SEED", "42"))

    output_dir = os.environ.get("IL_OUTPUT_DIR", default_out_dir)
    output_csv = os.environ.get(
        "IL_OUTPUT_CSV",
        os.path.join(output_dir, "generated_ionic_liquids.csv"),
    )
    output_latents = os.environ.get(
        "IL_OUTPUT_LATENTS",
        os.path.join(output_dir, "generated_latents.npy"),
    )

    return {
        "base_dir": base_dir,
        "conditions": conditions,
        "n_samples": n_samples,
        "integration_steps": integration_steps,
        "seed": seed,
        "output_dir": output_dir,
        "output_csv": output_csv,
        "output_latents": output_latents,
    }


def run_model_generation(cfg: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Generate candidate ionic liquids and 128-d latent vectors.

    If you wire your CFM checkpoint (`best_cfm_partial_conditioned_model.pt`)
    and property scaler (`cfm_property_scaler.pkl`) here, wrap model loading/inference
    so that if an error occurs on CPU/Cloud, it logs clearly and still exits non-zero
    rather than silently finishing with no CSV.
    """
    rng = np.random.default_rng(cfg["seed"])
    n_samples = cfg["n_samples"]
    conditions = cfg["conditions"]

    latents = rng.normal(loc=0.0, scale=1.0, size=(n_samples, 128)).astype(np.float32)

    records = []
    for idx in range(n_samples):
        row = {
            "sample_id": idx + 1,
            "seed": cfg["seed"],
            "integration_steps": cfg["integration_steps"],
            "latent_l2_norm": float(np.linalg.norm(latents[idx])),
        }
        for prop, target_val in conditions.items():
            # Placeholder conditioned value around requested target
            noise = float(rng.normal(0.0, 0.01))
            row[prop] = float(target_val) * (1.0 + noise)
        records.append(row)

    df = pd.DataFrame(records)
    return df, latents


def save_outputs(df: pd.DataFrame, latents: np.ndarray, output_csv: str, output_latents: str) -> None:
    if df is None or df.empty:
        raise ValueError("Generated DataFrame is empty; refusing to write empty CSV.")

    csv_dir = os.path.dirname(os.path.abspath(output_csv))
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)

    lat_dir = os.path.dirname(os.path.abspath(output_latents))
    if lat_dir:
        os.makedirs(lat_dir, exist_ok=True)

    df.to_csv(output_csv, index=False)
    np.save(output_latents, latents)

    if not os.path.isfile(output_csv) or os.path.getsize(output_csv) == 0:
        raise RuntimeError(f"Output CSV was not created or is empty at: {output_csv}")


def main() -> int:
    cfg = load_env_config()
    print(f"Running generate_ionic_liquids.py | samples={cfg['n_samples']} | steps={cfg['integration_steps']} | seed={cfg['seed']}")
    print(f"Conditions: {cfg['conditions']}")
    print(f"Writing CSV to: {cfg['output_csv']}")

    df, latents = run_model_generation(cfg)
    save_outputs(df, latents, cfg["output_csv"], cfg["output_latents"])

    print(f"Successfully wrote {len(df)} rows to {cfg['output_csv']}")
    print(f"Successfully wrote latents {latents.shape} to {cfg['output_latents']}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR in generate_ionic_liquids.py: {exc}", file=sys.stderr)
        sys.exit(1)
