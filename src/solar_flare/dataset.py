"""SDOML v2 Zarr dataset with GOES M/X labels."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import s3fs
import torch
import zarr
from torch.utils.data import Dataset

from solar_flare.labels import label_mx_in_horizon, load_goes_events_years


class SDOMLSequenceDataset(Dataset):
    """
    SDOML v2 layout: root[year][channel] -> (T, 512, 512).

    Each sample is the sequence ending at frame index `end_idx` with GOES label
    for any M/X peak in (t_end, t_end + horizon_hours].
    """

    def __init__(
        self,
        s3_path: str,
        years: Sequence[str],
        channels: Sequence[str],
        sequence_length: int = 8,
        cadence_minutes: int = 6,
        horizon_hours: float = 24.0,
        goes_cache_dir: Path | str = "cache",
        goes_base_url: str | None = None,
        indices: Sequence[int] | None = None,
        use_s3: bool = True,
    ):
        self.sequence_length = sequence_length
        self.channels = list(channels)
        self.horizon_hours = horizon_hours
        self.cadence = pd.Timedelta(minutes=cadence_minutes)

        if use_s3:
            self.fs = s3fs.S3FileSystem(anon=True)
            store = s3fs.S3Map(root=s3_path, s3=self.fs, check=False)
        else:
            store = s3_path
        self.root = zarr.open(store, mode="r")

        self.year_groups: dict = {}
        self.year_lengths: dict[str, int] = {}
        for year in years:
            if year not in self.root:
                raise KeyError(f"Year {year} not in Zarr store; keys={list(self.root.keys())}")
            g = self.root[year]
            self.year_groups[year] = g
            lengths = []
            for ch in self.channels:
                if ch not in g:
                    raise KeyError(f"Channel {ch} missing under year {year}; keys={list(g.keys())}")
                lengths.append(g[ch].shape[0])
            self.year_lengths[year] = min(lengths)

        self.years = list(years)
        self._build_index()
        goes_years = [int(y) for y in self.years]
        self.goes_mx = load_goes_events_years(
            goes_years, Path(goes_cache_dir), base_url=goes_base_url
        )
        if indices is not None:
            self.entries = [self.entries[i] for i in indices]
            self.frame_times = pd.Series([e[2] for e in self.entries])

    def _build_index(self) -> None:
        self.entries: list[tuple[str, int, pd.Timestamp]] = []
        for year in self.years:
            n = self.year_lengths[year]
            year_start = pd.Timestamp(f"{year}-01-01", tz="UTC")
            for end_idx in range(self.sequence_length - 1, n):
                t_end = year_start + end_idx * self.cadence
                self.entries.append((year, end_idx, t_end))
        self.frame_times = pd.Series([e[2] for e in self.entries])

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        year, end_idx, t_end = self.entries[idx]
        g = self.year_groups[year]
        start = end_idx - self.sequence_length + 1
        frames = []
        for ch in self.channels:
            sl = g[ch][start : end_idx + 1]
            frames.append(np.asarray(sl, dtype=np.float32))
        images = np.stack(frames, axis=1)
        images = np.log1p(np.maximum(images, 0.0))
        for c in range(images.shape[1]):
            band = images[:, c]
            mu, sig = band.mean(), band.std() + 1e-6
            images[:, c] = (band - mu) / sig

        y = label_mx_in_horizon(t_end, self.goes_mx, self.horizon_hours)
        x = torch.from_numpy(images)
        return x, torch.tensor(y, dtype=torch.float32)