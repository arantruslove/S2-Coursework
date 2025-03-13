import jax.numpy as jnp
import pandas as pd
from importlib import resources
from s2_utilities import data


def load_hole_data():
    """Loads the hole positions from CSV inside the package."""
    with resources.files(data).joinpath("1-Fragment_C_Hole_Measurements.csv").open(
        "r"
    ) as f:
        df = pd.read_csv(f)
    x = jnp.array(df["Mean(X)"])
    y = jnp.array(df["Mean(Y)"])
    sections = jnp.array(df["Section ID"])
    indices = jnp.arange(1, len(x) + 1)

    # Combining into a single list of pairs of coordinates
    holes = jnp.stack((x, y, indices, sections), axis=1)
    return holes
