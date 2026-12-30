"""Chronological train/val/test index splits."""

from __future__ import annotations

import pandas as pd


def chronological_masks(
    frame_times: pd.Series,
    train_end: str,
    val_end: str,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    t = pd.to_datetime(frame_times, utc=True)
    train_end_t = pd.Timestamp(train_end, tz="UTC")
    val_end_t = pd.Timestamp(val_end, tz="UTC")
    train_m = t <= train_end_t
    val_m = (t > train_end_t) & (t <= val_end_t)
    test_m = t > val_end_t
    return train_m, val_m, test_m


def valid_sequence_indices(
    num_frames: int,
    sequence_length: int,
    time_mask: pd.Series,
) -> list[int]:
    """Window end indices i where frames [i-T+1, i] all lie in time_mask."""
    valid = []
    for i in range(sequence_length - 1, num_frames):
        if time_mask.iloc[i - sequence_length + 1 : i + 1].all():
            valid.append(i)
    return valid