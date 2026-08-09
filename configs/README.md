# configs/

YAML configuration files loaded by `src/utils/config_loader.py`.

| File | Purpose |
|---|---|
| `data.yaml` | Query dates, ingestion options, patch extraction, ROI coordinates |
| `models.yaml` | Hyperparameter defaults for all six classifiers |
| `deployment.yaml` | Paths, logging level |

All files are merged into a single dict by `load_config()`:

```python
from src.utils.config_loader import load_config
cfg = load_config()
start_date  = cfg["query"]["start_date"]
roi_coords  = cfg["processing"]["roi_coords"]   # [x1, y1, x2, y2]
poly_degree = cfg["models"]["poly"]["degree"]
```

## Key parameters

### `data.yaml → processing.roi_coords`

```yaml
processing:
  roi_coords: [100, 700, 300, 1000]   # [x1, y1, x2, y2]
```

Defines the pixel-space bounding box of the IRIS-annotated region within each
chunk.  `load.py` crops `chunk[y1:y2, x1:x2]` before applying the mask.
**This must match the viewport used in IRIS when the mask was created.**
The IRIS interface displays the coordinates in the bottom-left corner of the
annotation window.

| Value | Meaning |
|---|---|
| `x1=100, x2=300` | Columns 100–299 of the chunk (width = 200 px) |
| `y1=700, y2=1000` | Rows 700–999 of the chunk (height = 300 px) |

The mask (`data/external/masks/mask.png`) must be exactly 300×200 px.

### `data.yaml → ingestion.n_chunks`

Number of horizontal strips the scene is divided into (default 5).  The mask
annotates one chunk; the ROI offsets are relative to that chunk's coordinate
system, not the full scene.

## Overriding at runtime

Most values can also be overridden via environment variables — see the
`# Override via ...` comments in each file and `src/utils/mlflow_utils.py`.

## Adding new parameters

Add keys to the appropriate YAML file and consume them via `load_config()`.
Avoid hardcoding values directly in Python files.
