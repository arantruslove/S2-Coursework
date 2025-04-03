import jax.numpy as jnp
import pandas as pd
from importlib import resources
from s2_utilities import data


def load_hole_data():
    """
    Load hole position data from a CSV file included in the package.

    Reads X and Y coordinates, section IDs, and assigns a 1-based index to each hole.

    Returns:
        tuple: A tuple containing:
            - x (jnp.ndarray): Array of x-coordinates.
            - y (jnp.ndarray): Array of y-coordinates.
            - indices (jnp.ndarray): Array of hole indices (1-based).
            - sections (jnp.ndarray): Array of section IDs for each hole.
    """
    with resources.files(data).joinpath("1-Fragment_C_Hole_Measurements.csv").open(
        "r"
    ) as f:
        df = pd.read_csv(f)
    x = jnp.array(df["Mean(X)"])
    y = jnp.array(df["Mean(Y)"])
    sections = jnp.array(df["Section ID"])
    indices = jnp.arange(1, len(x) + 1)

    # Combining into a single list of pairs of coordinates
    return x, y, indices, sections
