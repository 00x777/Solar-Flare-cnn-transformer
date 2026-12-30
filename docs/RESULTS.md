# Results

Metrics are written by training to **`docs/RESULTS.json`** (created after you run `train.py`).

## Reproduce (Colab or local)

```bash
pip install -r requirements.txt
set PYTHONPATH=src          # Windows
export PYTHONPATH=src       # Linux / macOS
python -m solar_flare.train --config configs/default.yaml --device cuda
```

Default config uses **`sdomlv2_small.zarr`** (year 2010) and caps batches for Colab runtime. Scale `years`, `s3_path`, and `max_*_batches` for full experiments.

## Baselines (to add)

- Climatology (train positive rate)
- Persistence (M/X in previous 24 h)

Compare on the **same test index set** with threshold tuned on **validation only**.