"""Core modules for the automated parking system."""

from .occupancy import OccupancyManager, SpaceState
from .parking_spaces import ParkingSpace, load_parking_spaces

__all__ = ["OccupancyManager", "SpaceState", "ParkingSpace", "load_parking_spaces"]
