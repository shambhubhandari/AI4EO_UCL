# tests/

pytest test suite for the ML pipeline.

| File | Covers |
|---|---|
| `test_transform.py` | `engineer_features`, `build_ml_dataset`, `process_raw_to_interim` |
| `test_model.py` | `PolynomialRegressor`, GP clamping formula, `NeuralNetworkRegressor` (slow) |
| `test_config.py` | `load_config` with real and empty config directories |

## Running tests

```bash
export PYTHONPATH=$(pwd)

# Fast tests only (no TensorFlow / GPy required)
pytest tests/ -v

# Include slow tests (requires TF)
pytest tests/ -v -m slow
```

## Test markers

| Marker | Description |
|---|---|
| `@pytest.mark.slow` | Tests that require TensorFlow or GPy |

Configure markers in `pytest.ini`.

## Adding tests

Follow the existing pattern: use synthetic numpy data, avoid file I/O
where possible (use `tmp_path` fixture when files are needed), and mock
heavy dependencies with `monkeypatch` or `unittest.mock.patch`.
