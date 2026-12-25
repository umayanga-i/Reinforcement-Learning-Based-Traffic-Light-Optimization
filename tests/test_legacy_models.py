"""Optional compatibility probe for the original local reference checkout."""
import shutil

import numpy as np
import pytest
import tensorflow as tf

from traffic_control.config import ROOT


@pytest.mark.parametrize("number", [2, 3])
def test_legacy_inference(number, tmp_path):
    source = ROOT / "reference" / "models" / f"model_{number}" / "trained_model.h5"
    if not source.is_file():
        pytest.skip("Optional legacy checkpoint unavailable")
    model = tf.keras.models.load_model(shutil.copy2(source, tmp_path), compile=False)
    assert model.input_shape == (None, 80)
    q = model(np.zeros((1, 80), dtype=np.float32)).numpy()
    assert q.shape == (1, 4) and np.isfinite(q).all()
