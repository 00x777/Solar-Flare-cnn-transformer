# Data provenance

## Imagery — NASA SDOML v2

- **Registry:** https://registry.opendata.aws/sdoml-fdl/
- **Default dev path:** `s3://gov-nasa-hdrl-data1/contrib/fdl-sdoml/fdl-sdoml-v2/sdomlv2_small.zarr`
- **Layout:** `root[year][channel]` → array shape `(T, 512, 512)`
- **Channels used by default:** `171A`, `193A`, `211A`
- **Cadence assumption:** 6 minutes between frames (SDOML AIA standard)

## Labels — GOES X-ray flares

- **Source:** NASA/GSFC Heliosphere Event Repository yearly listings  
  `https://hesperia.gsfc.nasa.gov/goes/goes_event_listings/goes_xray_event_list_{year}.txt`
- **Positive class:** peak class **≥ M1.0** (includes all X-class)
- **Forecast window:** any M/X **peak** in **(t_end, t_end + 24 hours]**
- **Scope:** full-disk Sun (not per–active-region in v0.1)

## Splits (default config)

| Split | End boundary (sequence end time, UTC) |
|-------|----------------------------------------|
| Train | ≤ 2010-09-01 |
| Val   | 2010-09-01 – 2010-11-01 |
| Test  | > 2010-11-01 |

## Citation

> Galvez, R., et al. 2019, *ApJS*, 242, 7  
> Solar Dynamics Observatory (SDO) Machine Learning Dataset — https://registry.opendata.aws/sdoml-fdl/