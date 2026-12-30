"""Download GOES X-ray flare lists for configured years."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from solar_flare.labels import download_goes_year, load_goes_events


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cache = Path(cfg["goes"]["cache_dir"])
    base = cfg["goes"].get("base_url")
    for year in cfg["years"]:
        y = int(year)
        path = download_goes_year(y, cache, base_url=base)
        df = load_goes_events(path)
        mx = df["is_mx"].sum() if not df.empty else 0
        print(f"{year}: {len(df)} events, {mx} M/X")


if __name__ == "__main__":
    main()