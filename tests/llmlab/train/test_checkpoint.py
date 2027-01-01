import numpy as np

from llmlab.train.checkpoint import _restore_numpy_rng_state, _serialize_numpy_rng_state


def test_restoring_numpy_rng_state_reproduces_next_values() -> None:
    """The serialized NumPy RNG state reproduces the next random values exactly."""
    original_state = np.random.get_state()
    try:
        np.random.seed(123)
        saved_state = _serialize_numpy_rng_state()

        expected = np.random.random(5)
        np.random.random(5)

        _restore_numpy_rng_state(saved_state)
        actual = np.random.random(5)

        np.testing.assert_array_equal(actual, expected)
    finally:
        np.random.set_state(original_state)
