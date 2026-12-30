"""GOES X-ray flare lists and 24h M/X label logic."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

# Peak class like M2.3, X1.1, C5.7
_CLASS_RE = re.compile(r"^([BXCM])(\d+(?:\.\d+)?)$", re.IGNORECASE)

GOES_BASE = (
    "https://hesperia.gsfc.nasa.gov/goes/goes_event_listings/"
    "goes_xray_event_list_{year}.txt"
)


def parse_flare_class(class_str: str) -> tuple[str, float]:
    s = class_str.strip().upper()
    m = _CLASS_RE.match(s)
    if not m:
        return "?", 0.0
    letter, mag = m.group(1), float(m.group(2))
    return letter, mag


def is_mx_class(class_str: str, min_letter: str = "M", min_mag: float = 1.0) -> bool:
    letter, mag = parse_flare_class(class_str)
    if letter == "X":
        return True
    if letter == "M":
        return mag >= min_mag
    return False


def download_goes_year(year: int, cache_dir: Path, base_url: str | None = None) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"goes_xray_{year}.txt"
    if out.exists() and out.stat().st_size > 0:
        return out
    url = (base_url or GOES_BASE).format(year=year)
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    out.write_text(resp.text, encoding="utf-8", errors="replace")
    return out


def load_goes_events(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("GOES") or line.startswith("Written"):
            continue
        if line.startswith("Columns:") or line.startswith("Date,"):
            continue
        if "events were retrieved" in line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        date_str, start_str, peak_str, end_str, flare_class = parts[:5]
        try:
            peak_ts = pd.to_datetime(
                f"{date_str} {peak_str}", format="%d-%b-%Y %H:%M", utc=True
            )
            start_ts = pd.to_datetime(
                f"{date_str} {start_str}", format="%d-%b-%Y %H:%M", utc=True
            )
        except (ValueError, pd.errors.ParserError):
            continue
        letter, mag = parse_flare_class(flare_class)
        rows.append(
            {
                "peak_time": peak_ts,
                "start_time": start_ts,
                "class_str": flare_class,
                "class_letter": letter,
                "class_magnitude": mag,
                "is_mx": is_mx_class(flare_class),
                "active_region": parts[5] if len(parts) > 5 and parts[5][0].isdigit() else None,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("peak_time").reset_index(drop=True)
    return df


def load_goes_events_years(
    years: Iterable[int], cache_dir: Path, base_url: str | None = None
) -> pd.DataFrame:
    frames = []
    for year in years:
        path = download_goes_year(year, cache_dir, base_url=base_url)
        part = load_goes_events(path)
        if not part.empty:
            frames.append(part)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values("peak_time")


def label_mx_in_horizon(
    t_end: pd.Timestamp,
    goes_mx: pd.DataFrame,
    horizon_hours: float = 24.0,
) -> float:
    """1.0 if any M/X peak occurs in (t_end, t_end + horizon]."""
    if goes_mx.empty:
        return 0.0
    t_end = pd.Timestamp(t_end).tz_localize("UTC") if t_end.tzinfo is None else pd.Timestamp(t_end)
    t_hi = t_end + pd.Timedelta(hours=horizon_hours)
    peaks = goes_mx[goes_mx["is_mx"]]
    if peaks.empty:
        return 0.0
    mask = (peaks["peak_time"] > t_end) & (peaks["peak_time"] <= t_hi)
    return 1.0 if mask.any() else 0.0