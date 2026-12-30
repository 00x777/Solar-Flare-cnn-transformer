# Solar-Flare-cnn-transformer

Machine-learning pipeline for **24-hour-ahead prediction of M- and X-class solar flares** using a **CNN–Transformer** model trained on multi-wavelength imagery from NASA’s **[Solar Dynamics Observatory (SDO)](https://science.nasa.gov/mission/sdo/)**, delivered through the curated **[SDO Machine Learning (SDOML) v2](https://sdoml.github.io/)** dataset.

## Visual overview (free NASA media)

Training data for this project are **scientific image sequences** like those below—not stock photos. The model learns from **SDOML v2** arrays on AWS; these visuals explain what that looks like.

[![NASA SDO — three years of Sun at 171 Å (SDO/AIA)](https://img.youtube.com/vi/piuKlpJmjfg/hqdefault.jpg)](https://www.youtube.com/watch?v=piuKlpJmjfg)

**Official NASA Goddard video:** [*SDO: Three Years of Sun in Three Minutes*](https://www.youtube.com/watch?v=piuKlpJmjfg) (NASA Goddard YouTube).  
**NASA SVS catalog page:** [Three Years of SDO Images (SVS #11255)](https://svs.gsfc.nasa.gov/11255/) · [NASA Science mirror](https://science.nasa.gov/svs/three-years-of-sdo-images/)

[![NASA SDO AIA 171 Å composite still (SVS #11255)](https://assets.science.nasa.gov/dynamicimage/assets/science/cds/svs/a010000/a011200/a011255/Timelapse_Sun_1080-16x9.jpg?w=1024&h=576&fit=clip)](https://svs.gsfc.nasa.gov/11255/)

*Still: composite SDO/AIA 171 Å timelapse. Credit **NASA’s Goddard Space Flight Center / SDO / S. Wiessinger** (public domain).*

| Media | Authoritative source | License / use |
|-------|----------------------|----------------|
| Video | [YouTube: NASA Goddard](https://www.youtube.com/watch?v=piuKlpJmjfg) · [SVS #11255](https://svs.gsfc.nasa.gov/11255/) | NASA **public domain**; credit Goddard/SDO |
| Still | [NASA SVS #11255](https://svs.gsfc.nasa.gov/11255/) | Same |
| ML training frames | [SDOML v2 — AWS Open Data](https://registry.opendata.aws/sdoml-fdl/) | Unrestricted per registry; cite SDOML |
| NASA media policy | [NASA Images and Media](https://www.nasa.gov/nasa-brand-center/images-and-media/) | Attribution guidance |

**Repository note:** README media are **hotlinked** from NASA/YouTube. We do **not** commit large `.png`, `.gif`, or `.mp4` files here so git stays small. Add your own result figures under `figures/` locally (see `.gitignore`).

## What this project does

Solar flares are explosive releases of magnetic energy in sunspot **active regions**. The GOES X-ray flux defines flare size; **M** (≥ 10⁻⁶ W m⁻²) and **X** (≥ 10⁻⁵ W m⁻²) classes drive space weather impacts (radio blackouts, radiation storms, geomagnetic activity).

This repository implements a **binary probabilistic forecast**:

- **Input:** a short **sequence** of SDO images (e.g. AIA extreme ultraviolet and, when used, HMI vector magnetograms) over an active region, preprocessed for ML.
- **Output:** the probability that **at least one M- or X-class flare** occurs in the **next 24 hours** after the end of that sequence.
- **Model:** a **shared CNN** encodes each timestep into a spatial embedding; a **Transformer encoder** models temporal evolution across the sequence; an MLP head outputs a flare logit.

Training and evaluation are orchestrated in [`ML_based_Solar_Flare_Prediction.ipynb`](ML_based_Solar_Flare_Prediction.ipynb) (Colab-friendly), with metrics suited to rare events (**TSS**, **HSS**, **ROC-AUC**, calibration curves).

## Where the data come from (NASA and related official sources)

### Mission: NASA Solar Dynamics Observatory (SDO)

SDO has continuously observed the Sun since February 2010. This project uses SDO data packaged for ML, not raw Level‑1 FITS alone.

| Resource | Description |
|----------|-------------|
| [SDO – NASA Science](https://science.nasa.gov/mission/sdo/) | Mission overview and science goals |
| [SDO – Goddard Space Flight Center](https://sdo.gsfc.nasa.gov/) | Mission site, instruments, and public imagery |

**Instruments relevant to this pipeline:**

- **AIA** (Atmospheric Imaging Assembly) — full-disk EUV/UV imaging (e.g. 171 Å, 193 Å, 211 Å coronal channels).
- **HMI** (Helioseismic and Magnetic Imager) — photospheric line-of-sight and **vector magnetograms** (B_x, B_y, B_z), often used for flare-productive magnetic complexity.

### Dataset: SDOML v2 (SDO Machine Learning Dataset)

SDOML is a **NASA-associated, ML-ready** reprocessing of SDO **AIA**, **HMI**, and **EVE** data into chunked **Zarr** stores (512×512 spatial sampling, standardized cadence, metadata preserved). Version 2 extends coverage through **2020** and updates AIA calibration handling relative to SDOML v1.

| Resource | Description |
|----------|-------------|
| [SDOML dataset home](https://sdoml.github.io/) | Documentation, tutorials, and SDOML 2.0 overview |
| [SDO ML Dataset – NASA Science Data Portal (AWS Open Data)](https://science.data.nasa.gov/about/aws-open-data-registry) | NASA listing of open datasets on AWS (includes SDOML) |
| [SDO Machine Learning Dataset – AWS Open Data Registry](https://registry.opendata.aws/sdoml-fdl/) | **Primary registry entry**: bucket ARN, wavebands, cadence, citation guidance |
| [SDOMLv2 processing repository](https://github.com/SDOML/SDOMLv2) | Scripts used to build v2 Zarr products from SDO data |

**Public AWS S3 location (anonymous access, no AWS account required for listing/reads as documented on the registry):**

```text
s3://gov-nasa-hdrl-data1/contrib/fdl-sdoml/fdl-sdoml-v2/
```

Common Zarr prefixes used in this repo’s notebook:

- `.../sdomlv2.zarr` — AIA multi-waveband stacks  
- `.../sdomlv2_hmi.zarr` — HMI vector field components  
- `.../sdomlv2_small.zarr` — smaller subset for development  

CLI example from the [AWS Open Data Registry](https://registry.opendata.aws/sdoml-fdl/):

```bash
aws s3 ls --no-sign-request s3://gov-nasa-hdrl-data1/contrib/fdl-sdoml/
```

### Flare labels (forecast target)

M/X-class **labels** are derived from **GOES X-ray sensor (XRS)** flare records (standard 1–8 Å flux classification), not from SDOML image cubes themselves. Operational flare lists are maintained by NOAA’s Space Weather Prediction Center; scientific archives are widely used for ML training and must be **time-aligned** and **associated with the correct active region** for each training window.

| Resource | Description |
|----------|-------------|
| [NOAA SWPC – Geospace / GOES products](https://www.swpc.noaa.gov/) | Real-time and archival space weather context |
| [GOES XRS flare data (overview)](https://www.ngdc.noaa.gov/stp/satellite/goes/index.html) | NOAA archive of GOES solar X-ray measurements |

When publishing results, cite the **SDOML dataset registry** and the original SDOML paper (see below), plus the **GOES flare list** version you used for labels.

## Model architecture (summary)

1. **CNN:** per-timestep convolutions on 512×512 maps → fixed-size feature map → linear projection to token dimension 256.  
2. **Transformer:** self-attention over the sequence of tokens (short-term evolution of coronal/magnetic morphology).  
3. **Classifier:** temporal pooling + MLP → scalar logit; **BCE-with-logits** training for class imbalance.

See `src/solar_flare/model.py` and `src/solar_flare/dataset.py`.

## Quick start

### Python package (recommended)

```bash
pip install -r requirements.txt
# Windows
set PYTHONPATH=src
python -m solar_flare.train --config configs/default.yaml --device cuda
```

- **`src/solar_flare/`** — SDOML v2 loader, **GOES M/X labels**, CNN–Transformer, metrics  
- **`configs/default.yaml`** — small S3 store (`sdomlv2_small.zarr`, year 2010)  
- **`docs/DATA.md`** — provenance and label definition  

### Colab notebook

[`ML_based_Solar_Flare_Prediction.ipynb`](ML_based_Solar_Flare_Prediction.ipynb) is the original Colab walkthrough; prefer cloning this repo and `PYTHONPATH=src` so you use the same code as GitHub.

## Suggested citation

**SDOML / SDO ML dataset (AWS registry):**

> Solar Dynamics Observatory (SDO) Machine Learning Dataset was accessed on *DATE* from https://registry.opendata.aws/sdoml-fdl/

**Foundational dataset paper:**

> Galvez, R., et al. 2019, *ApJS*, 242, 7 — “A Machine-learning Data Set Prepared from the NASA Solar Dynamics Observatory Mission” ([ADS](http://adsabs.harvard.edu/abs/2019ApJS..242....7G))

## License

See [LICENSE](LICENSE) in this repository. SDOML data on AWS are described as **unrestricted** on the [Open Data Registry](https://registry.opendata.aws/sdoml-fdl/); always follow NASA/NOAA citation and usage guidance for the specific products you use.