"""Stage-1 execution-level acceleration diagnostics for frozen VLAs."""

from .geometry import (
    axis_angle_to_rotmat,
    compose_axis_angle_deltas,
    decompose_path_error,
    empirical_response_gain,
    orientation_error_rad,
    rotmat_to_axis_angle,
)
from .intent import ChunkIntent, extract_chunk_intent
from .schedules import (
    build_time_matched_schedule,
    compress_chunk_by_schedule,
)

__all__ = [
    "axis_angle_to_rotmat",
    "rotmat_to_axis_angle",
    "compose_axis_angle_deltas",
    "orientation_error_rad",
    "decompose_path_error",
    "empirical_response_gain",
    "ChunkIntent",
    "extract_chunk_intent",
    "build_time_matched_schedule",
    "compress_chunk_by_schedule",
]
