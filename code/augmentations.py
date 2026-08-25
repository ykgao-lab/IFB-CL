"""Signal transforms used by the final TIM experiments."""

import numpy as np


class Normalize:
    """Normalize an I/Q sample by its per-sample standard deviation."""

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - np.mean(x)) / np.std(x)


class RandomFilter:
    """Apply the complex FIR perturbation used for WiSig training views."""

    def __init__(self, shape: int):
        self.shape = shape
        self.mean = 1.0 / (shape * 2.0)
        self.std = np.sqrt(1.0 / (shape * 2.0 + 1.0))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        coeff = np.random.normal(self.mean, self.std, self.shape)
        coeff = coeff + 1j * np.random.normal(self.mean, self.std, self.shape)
        signal = x[0, :] + 1j * x[1, :]
        filtered = np.convolve(signal, coeff, mode="same")
        return np.asarray([filtered.real, filtered.imag], dtype=np.float32)
