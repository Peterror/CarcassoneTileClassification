"""
Enum definitions for tile classification.
Matches iOS Swift enums for consistency.
"""

from enum import IntEnum

class EdgeType(IntEnum):
    """
    Edge types for tile classification.
    Order matches iOS: field=0, road=1, city=2, river=3
    """
    FIELD = 0   # 'g' in filename
    ROAD = 1    # 'r' in filename
    CITY = 2    # 'c' in filename
    RIVER = 3   # 'w' in filename

    @classmethod
    def from_char(cls, char: str) -> 'EdgeType':
        mapping = {'g': cls.FIELD, 'r': cls.ROAD, 'c': cls.CITY, 'w': cls.RIVER}
        return mapping[char.lower()]

    @property
    def char(self) -> str:
        return ['g', 'r', 'c', 'w'][self.value]


class TileFeature(IntEnum):
    """Binary tile features."""
    SHIELD = 0            # 's' in filename
    MONASTERY = 1         # 'm' in filename
    SEPARATED_CITIES = 2  # 'X' in filename


# Number of classes for model outputs
NUM_EDGE_CLASSES = len(EdgeType)  # 4
NUM_FEATURES = len(TileFeature)   # 3
