import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import pytest
from tt.config import load_config

torch.set_num_threads(2)

@pytest.fixture
def smoke_cfg():
    return load_config(Path(__file__).resolve().parents[1]/"configs/smoke.yaml")
