"""Exact small-sample Gaussian-process regression with a Matérn-5/2 kernel."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

from .reduction import pairwise_squared_distances


def _matern52(d2: np.ndarray, amplitude: float, length_scale: float) -> tuple[np.ndarray, np.ndarray]:
    distance = np.sqrt(np.maximum(d2, 0.0))
    scaled = np.sqrt(5.0) * distance / length_scale
    base = (1.0 + scaled + scaled**2 / 3.0) * np.exp(-scaled)
    derivative_log_length = (
        amplitude * np.exp(-scaled) * scaled**2 * (1.0 + scaled) / 3.0
    )
    return amplitude * base, derivative_log_length


def _stationary_kernel(
    d2: np.ndarray,
    amplitude: float,
    length_scale: float,
    family: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return an isotropic stationary kernel and dK/d(log length scale)."""
    d2 = np.maximum(np.asarray(d2, dtype=np.float64), 0.0)
    if family == "matern52":
        return _matern52(d2, amplitude, length_scale)
    distance = np.sqrt(d2)
    if family == "matern12":
        scaled = distance / length_scale
        signal = amplitude * np.exp(-scaled)
        return signal, signal * scaled
    if family == "matern32":
        scaled = np.sqrt(3.0) * distance / length_scale
        exponential = np.exp(-scaled)
        signal = amplitude * (1.0 + scaled) * exponential
        return signal, amplitude * exponential * scaled**2
    if family == "rbf":
        scaled2 = d2 / (length_scale**2)
        signal = amplitude * np.exp(-0.5 * scaled2)
        return signal, signal * scaled2
    raise ValueError(f"unsupported stationary kernel family: {family}")


@dataclass
class ExactMatern52GPR:
    optimizer_restarts: int = 3
    seed: int = 0
    jitter: float = 1e-8
    kernel_family: str = "matern52"
    x_mean_: np.ndarray | None = None
    x_scale_: np.ndarray | None = None
    y_mean_: float | None = None
    y_scale_: float | None = None
    x_train_: np.ndarray | None = None
    alpha_: np.ndarray | None = None
    cho_: tuple[np.ndarray, bool] | None = None
    theta_: np.ndarray | None = None
    optimization_result_: dict[str, float | int | bool] | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "ExactMatern52GPR":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if x.ndim != 2 or len(x) != len(y) or len(y) < 2:
            raise ValueError("invalid GPR training arrays")
        if self.kernel_family not in {"matern12", "matern32", "matern52", "rbf"}:
            raise ValueError(f"unsupported kernel family: {self.kernel_family}")
        self.x_mean_ = x.mean(axis=0)
        self.x_scale_ = x.std(axis=0)
        self.x_scale_[self.x_scale_ == 0.0] = 1.0
        x_scaled = (x - self.x_mean_) / self.x_scale_
        self.y_mean_ = float(y.mean())
        self.y_scale_ = float(y.std())
        if self.y_scale_ == 0.0:
            self.y_scale_ = 1.0
        y_scaled = (y - self.y_mean_) / self.y_scale_
        d2 = pairwise_squared_distances(x_scaled)
        identity = np.eye(len(x_scaled))

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            amplitude, length_scale, noise = np.exp(theta)
            signal, d_signal_log_length = _stationary_kernel(
                d2, amplitude, length_scale, self.kernel_family
            )
            kernel = signal + (noise + self.jitter) * identity
            try:
                factor = cho_factor(kernel, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e30, np.zeros(3)
            alpha = cho_solve(factor, y_scaled, check_finite=False)
            log_det = 2.0 * np.sum(np.log(np.diag(factor[0])))
            nll = 0.5 * (y_scaled @ alpha + log_det + len(y_scaled) * np.log(2 * np.pi))
            inverse = cho_solve(factor, identity, check_finite=False)
            common = 0.5 * (inverse - np.outer(alpha, alpha))
            gradient = np.array(
                [
                    np.sum(common * signal),
                    np.sum(common * d_signal_log_length),
                    np.trace(common) * noise,
                ]
            )
            return float(nll), gradient

        generator = np.random.default_rng(self.seed)
        starts = [np.log([1.0, np.sqrt(x.shape[1]), 0.05])]
        for _ in range(max(0, self.optimizer_restarts - 1)):
            starts.append(
                np.array(
                    [
                        generator.uniform(-1.0, 1.0),
                        generator.uniform(-1.0, 2.0),
                        generator.uniform(-5.0, -1.0),
                    ]
                )
            )
        bounds = [(-6.0, 6.0), (-6.0, 6.0), (-10.0, 2.0)]
        results = [
            minimize(objective, start, method="L-BFGS-B", jac=True, bounds=bounds)
            for start in starts
        ]
        best = min(results, key=lambda result: float(result.fun))
        self.theta_ = np.asarray(best.x, dtype=np.float64)
        amplitude, length_scale, noise = np.exp(self.theta_)
        signal, _ = _stationary_kernel(
            d2, amplitude, length_scale, self.kernel_family
        )
        kernel = signal + (noise + self.jitter) * identity
        self.cho_ = cho_factor(kernel, lower=True, check_finite=False)
        self.alpha_ = cho_solve(self.cho_, y_scaled, check_finite=False)
        self.x_train_ = x_scaled
        self.optimization_result_ = {
            "success": bool(best.success),
            "nll": float(best.fun),
            "iterations": int(best.nit),
            "amplitude": float(amplitude),
            "length_scale": float(length_scale),
            "noise_variance": float(noise),
            "kernel_family": self.kernel_family,
        }
        return self

    def predict(self, x: np.ndarray, return_std: bool = False):
        required = (
            self.x_mean_,
            self.x_scale_,
            self.y_mean_,
            self.y_scale_,
            self.x_train_,
            self.alpha_,
            self.cho_,
            self.theta_,
        )
        if any(value is None for value in required):
            raise RuntimeError("GPR model is not fitted")
        x_scaled = (np.asarray(x, dtype=np.float64) - self.x_mean_) / self.x_scale_
        amplitude, length_scale, noise = np.exp(self.theta_)
        cross_d2 = pairwise_squared_distances(x_scaled, self.x_train_)
        cross_kernel, _ = _stationary_kernel(
            cross_d2, amplitude, length_scale, self.kernel_family
        )
        mean_scaled = cross_kernel @ self.alpha_
        mean = mean_scaled * self.y_scale_ + self.y_mean_
        if not return_std:
            return mean
        triangular = self.cho_[0]
        projected = solve_triangular(
            triangular,
            cross_kernel.T,
            lower=self.cho_[1],
            check_finite=False,
        )
        variance_scaled = np.maximum(
            amplitude + noise - np.sum(projected**2, axis=0), 0.0
        )
        return mean, np.sqrt(variance_scaled) * self.y_scale_


@dataclass
class ExactAdditiveMatern52GPR:
    """Exact GPR with one independently scaled Matérn-5/2 kernel per block."""

    optimizer_restarts: int = 3
    seed: int = 0
    jitter: float = 1e-8
    block_names_: tuple[str, ...] | None = None
    x_means_: dict[str, np.ndarray] | None = None
    x_scales_: dict[str, np.ndarray] | None = None
    x_train_: dict[str, np.ndarray] | None = None
    y_mean_: float | None = None
    y_scale_: float | None = None
    alpha_: np.ndarray | None = None
    cho_: tuple[np.ndarray, bool] | None = None
    theta_: np.ndarray | None = None
    optimization_result_: dict[str, object] | None = None

    @staticmethod
    def _validate_blocks(blocks: dict[str, np.ndarray]) -> tuple[tuple[str, ...], int]:
        if not blocks:
            raise ValueError("additive GPR requires at least one feature block")
        names = tuple(sorted(blocks))
        row_counts = set()
        for name in names:
            values = np.asarray(blocks[name])
            if values.ndim != 2 or values.shape[1] < 1:
                raise ValueError(f"block {name} is not a non-empty 2D matrix")
            row_counts.add(values.shape[0])
        if len(row_counts) != 1:
            raise ValueError("feature blocks have different row counts")
        return names, row_counts.pop()

    def fit(
        self, blocks: dict[str, np.ndarray], y: np.ndarray
    ) -> "ExactAdditiveMatern52GPR":
        names, n_rows = self._validate_blocks(blocks)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(y) != n_rows or n_rows < 2:
            raise ValueError("invalid additive GPR training arrays")
        self.block_names_ = names
        self.x_means_ = {}
        self.x_scales_ = {}
        self.x_train_ = {}
        distance_matrices = []
        for name in names:
            values = np.asarray(blocks[name], dtype=np.float64)
            mean = values.mean(axis=0)
            scale = values.std(axis=0)
            scale[scale == 0.0] = 1.0
            standardized = (values - mean) / scale
            self.x_means_[name] = mean
            self.x_scales_[name] = scale
            self.x_train_[name] = standardized
            distance_matrices.append(pairwise_squared_distances(standardized))

        self.y_mean_ = float(y.mean())
        self.y_scale_ = float(y.std()) or 1.0
        y_scaled = (y - self.y_mean_) / self.y_scale_
        identity = np.eye(n_rows)
        n_blocks = len(names)

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            amplitudes = np.exp(theta[:n_blocks])
            length_scales = np.exp(theta[n_blocks : 2 * n_blocks])
            noise = float(np.exp(theta[-1]))
            signals = []
            length_derivatives = []
            for d2, amplitude, length_scale in zip(
                distance_matrices, amplitudes, length_scales, strict=True
            ):
                signal, derivative = _matern52(d2, amplitude, length_scale)
                signals.append(signal)
                length_derivatives.append(derivative)
            kernel = np.sum(signals, axis=0) + (noise + self.jitter) * identity
            try:
                factor = cho_factor(kernel, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e30, np.zeros_like(theta)
            alpha = cho_solve(factor, y_scaled, check_finite=False)
            log_det = 2.0 * np.sum(np.log(np.diag(factor[0])))
            nll = 0.5 * (y_scaled @ alpha + log_det + n_rows * np.log(2 * np.pi))
            inverse = cho_solve(factor, identity, check_finite=False)
            common = 0.5 * (inverse - np.outer(alpha, alpha))
            gradient = np.asarray(
                [np.sum(common * signal) for signal in signals]
                + [np.sum(common * derivative) for derivative in length_derivatives]
                + [np.trace(common) * noise]
            )
            return float(nll), gradient

        generator = np.random.default_rng(self.seed)
        starts = [
            np.concatenate(
                [
                    np.full(n_blocks, -np.log(n_blocks)),
                    np.asarray(
                        [0.5 * np.log(blocks[name].shape[1]) for name in names]
                    ),
                    np.asarray([np.log(0.05)]),
                ]
            )
        ]
        for _ in range(max(0, self.optimizer_restarts - 1)):
            starts.append(
                np.concatenate(
                    [
                        generator.uniform(-2.0, 0.5, n_blocks),
                        generator.uniform(-1.0, 2.0, n_blocks),
                        generator.uniform(-5.0, -1.0, 1),
                    ]
                )
            )
        bounds = [(-8.0, 6.0)] * n_blocks + [(-6.0, 6.0)] * n_blocks + [(-10.0, 2.0)]
        results = [
            minimize(objective, start, method="L-BFGS-B", jac=True, bounds=bounds)
            for start in starts
        ]
        best = min(results, key=lambda result: float(result.fun))
        self.theta_ = np.asarray(best.x, dtype=np.float64)
        amplitudes = np.exp(self.theta_[:n_blocks])
        length_scales = np.exp(self.theta_[n_blocks : 2 * n_blocks])
        noise = float(np.exp(self.theta_[-1]))
        signals = [
            _matern52(d2, amplitude, length_scale)[0]
            for d2, amplitude, length_scale in zip(
                distance_matrices, amplitudes, length_scales, strict=True
            )
        ]
        kernel = np.sum(signals, axis=0) + (noise + self.jitter) * identity
        self.cho_ = cho_factor(kernel, lower=True, check_finite=False)
        self.alpha_ = cho_solve(self.cho_, y_scaled, check_finite=False)
        amplitude_total = float(amplitudes.sum())
        self.optimization_result_ = {
            "success": bool(best.success),
            "nll": float(best.fun),
            "iterations": int(best.nit),
            "amplitudes": {name: float(value) for name, value in zip(names, amplitudes, strict=True)},
            "relative_amplitudes": {
                name: float(value / amplitude_total)
                for name, value in zip(names, amplitudes, strict=True)
            },
            "length_scales": {
                name: float(value)
                for name, value in zip(names, length_scales, strict=True)
            },
            "noise_variance": noise,
        }
        return self

    def predict(self, blocks: dict[str, np.ndarray], return_std: bool = False):
        required = (
            self.block_names_, self.x_means_, self.x_scales_, self.x_train_,
            self.y_mean_, self.y_scale_, self.alpha_, self.cho_, self.theta_,
        )
        if any(value is None for value in required):
            raise RuntimeError("additive GPR model is not fitted")
        names, n_rows = self._validate_blocks(blocks)
        if names != self.block_names_:
            raise ValueError("prediction blocks differ from fitted blocks")
        n_blocks = len(names)
        amplitudes = np.exp(self.theta_[:n_blocks])
        length_scales = np.exp(self.theta_[n_blocks : 2 * n_blocks])
        noise = float(np.exp(self.theta_[-1]))
        cross_signals = []
        for name, amplitude, length_scale in zip(
            names, amplitudes, length_scales, strict=True
        ):
            values = np.asarray(blocks[name], dtype=np.float64)
            standardized = (values - self.x_means_[name]) / self.x_scales_[name]
            d2 = pairwise_squared_distances(standardized, self.x_train_[name])
            cross_signals.append(_matern52(d2, amplitude, length_scale)[0])
        cross_kernel = np.sum(cross_signals, axis=0)
        mean_scaled = cross_kernel @ self.alpha_
        mean = mean_scaled * self.y_scale_ + self.y_mean_
        if not return_std:
            return mean
        projected = solve_triangular(
            self.cho_[0], cross_kernel.T, lower=self.cho_[1], check_finite=False
        )
        variance_scaled = np.maximum(
            float(amplitudes.sum()) + noise - np.sum(projected**2, axis=0), 0.0
        )
        return mean, np.sqrt(variance_scaled) * self.y_scale_
