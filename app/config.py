"""Configuration constants and metadata for AlarmSense.

Defines target dataset paths, process column names, fault metadata,
and ISA-18.2 alarm management delay configurations.
"""

from typing import Final, TypedDict


class FaultInfo(TypedDict):
    """Metadata attributes for a Tennessee Eastman Process operating condition."""

    name: str
    unit: str
    type: str
    description: str


# Path to preprocessed Parquet dataset
PARQUET_PATH: Final[str] = "data/processed/tep_3years.parquet"

# Target faults for multi-class detection and baseline normal operation
TARGET_FAULTS: Final[list[int]] = [0, 1, 2, 4, 5, 6, 7, 8, 10, 11, 13, 14]

# Default window size for rolling statistical features (in 3-min steps)
DEFAULT_WINDOW_SIZE: Final[int] = 20

# 52 Process measurement and manipulated variables:
# XMEAS(1)..XMEAS(41) and XMV(1)..XMV(11)
SENSOR_COLS: Final[list[str]] = [f"XMEAS({i})" for i in range(1, 42)] + [
    f"XMV({i})" for i in range(1, 12)
]

# Standard Tennessee Eastman Process fault definitions
FAULT_METADATA: Final[dict[int, FaultInfo]] = {
    0: {
        "name": "Normal",
        "unit": "Process-wide",
        "type": "None",
        "description": "Normal operation without induced process faults",
    },
    1: {
        "name": "A/C Feed Ratio Step",
        "unit": "Stream 4",
        "type": "Step",
        "description": "Step change in A/C feed ratio in Stream 4",
    },
    2: {
        "name": "B Composition Step",
        "unit": "Stream 4",
        "type": "Step",
        "description": "Step change in B composition in Stream 4",
    },
    4: {
        "name": "Reactor Cooling Water Inlet Temp Step",
        "unit": "Reactor cooling",
        "type": "Step",
        "description": "Step change in reactor cooling water inlet temperature",
    },
    5: {
        "name": "Condenser Cooling Water Inlet Temp Step",
        "unit": "Condenser cooling",
        "type": "Step",
        "description": "Step change in condenser cooling water inlet temperature",
    },
    6: {
        "name": "A Feed Loss",
        "unit": "Stream 1",
        "type": "Step",
        "description": "A feed loss (valve 1 closed / Stream 1 feed loss)",
    },
    7: {
        "name": "C Header Pressure Loss",
        "unit": "Stream 4",
        "type": "Step",
        "description": "C header pressure loss - reduced availability in Stream 4",
    },
    8: {
        "name": "A/B/C Feed Composition Random Variation",
        "unit": "Stream 4",
        "type": "Random Variation",
        "description": "Random variation in A, B, C feed composition in Stream 4",
    },
    10: {
        "name": "C Feed Temp Random Variation",
        "unit": "Stream 4",
        "type": "Random Variation",
        "description": "Random variation in C feed temperature in Stream 4",
    },
    11: {
        "name": "Reactor Cooling Water Temp Random Variation",
        "unit": "Reactor cooling",
        "type": "Random Variation",
        "description": "Random variation in reactor cooling water inlet temperature",
    },
    13: {
        "name": "Reaction Kinetics Slow Drift",
        "unit": "Reactor",
        "type": "Slow Drift",
        "description": "Slow drift in reaction kinetics",
    },
    14: {
        "name": "Reactor Cooling Water Valve Sticking",
        "unit": "Reactor cooling valve",
        "type": "Sticking",
        "description": "Reactor cooling water valve sticking",
    },
}

# ISA-18.2 chattering delay configuration (steps at 3-min sampling)
# Fast dynamics (flow, pressure) use 1 step (3 min);
# slower thermal and level dynamics use 2 steps (6 min).
ISA_DELAY_STEPS: Final[dict[str, int]] = {
    "flow_pressure": 1,
    "temp_level": 2,
    "flow": 1,
    "pressure": 1,
    "temperature": 2,
    "level": 2,
    "composition": 2,
}
