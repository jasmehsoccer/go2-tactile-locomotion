"""Terrain utilities module."""

# Import all utilities
try:
    from .utils import (
        load_cement_road_asset,
        load_stone_asset,
        load_stop_sign_asset,
        load_snow_tree_asset,
        load_oak_tree_asset,
        load_dead_wood_asset,
        random_quaternion,
        add_uneven_terrains
    )
except ImportError as e:
    print(f"Warning: Failed to import terrain utilities: {e}")
    # Define fallback functions
    def load_cement_road_asset(*args, **kwargs):
        return None
    def load_stone_asset(*args, **kwargs):
        return None
    def load_stop_sign_asset(*args, **kwargs):
        return None
    def load_snow_tree_asset(*args, **kwargs):
        return None
    def load_oak_tree_asset(*args, **kwargs):
        return None
    def load_dead_wood_asset(*args, **kwargs):
        return None
    def random_quaternion():
        import numpy as np
        return np.array([1, 0, 0, 0])
    def add_uneven_terrains(*args, **kwargs):
        pass


