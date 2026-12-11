from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import create_app
from state import AppState


def make_unit_vec(seed: int, dim: int = 512) -> list:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim)
    v = v / np.linalg.norm(v)
    return v.tolist()


def make_perturbed_vec(base: list, noise_scale: float, seed: int) -> list:
    rng = np.random.default_rng(seed)
    b = np.array(base, dtype=np.float64)
    v = b + rng.normal(scale=noise_scale, size=b.shape[0])
    v = v / np.linalg.norm(v)
    return v.tolist()


@pytest.fixture
def isolated_app(tmp_path: Path):
    """Create an isolated FastAPI app + AppState backed entirely by tmp_path."""
    repo_static = Path(__file__).resolve().parent.parent / "static"
    app_state = AppState(
        base_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        static_dir=repo_static,
        models_dir=tmp_path / "models",
        data_dir=tmp_path / "data",
    )
    application = create_app(app_state)
    client = TestClient(application)
    return client, app_state, tmp_path
