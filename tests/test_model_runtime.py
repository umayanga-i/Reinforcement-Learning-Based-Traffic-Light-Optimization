"""Verify Keras runtime compatibility independently of future DQN training."""
import numpy as np
import tensorflow as tf

from traffic_control.seeding import RunSeeds


def test_cpu_fit_save_reload(tmp_path):
    seeds = RunSeeds.derive(123, 0, 0)
    seeds.apply(tensorflow=True)
    sample = tf.random.uniform([2, 3])
    seeds.apply(tensorflow=True)
    np.testing.assert_array_equal(sample.numpy(), tf.random.uniform([2, 3]).numpy())
    with tf.device("/CPU:0"):
        model = tf.keras.Sequential([tf.keras.Input((3,)), tf.keras.layers.Dense(4)])
        model.compile(optimizer="adam", loss="mse")
        model.fit(sample, np.zeros((2, 4)), epochs=1, verbose=0)
        path = tmp_path / "smoke.keras"
        model.save(path)
        restored = tf.keras.models.load_model(path)
        np.testing.assert_allclose(model(sample), restored(sample))
