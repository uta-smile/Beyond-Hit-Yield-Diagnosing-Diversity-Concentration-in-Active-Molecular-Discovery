"""Shared molecular surrogate: ECFP4 fingerprints with a Tanimoto-kernel GP.

Every acquisition policy in this project uses *this* surrogate. That is the point:
if policies differed in their representation or model, a better embedding would be
indistinguishable from better planning, which is the single easiest way to fool
yourself in a benchmark like this.

The Tanimoto (MinMax on binary vectors) kernel is the standard choice for
fingerprint GPs and is positive definite on binary inputs.

Implemented directly in NumPy rather than through GPyTorch: the campaigns refit
a few thousand times across the sweep, the training sets stay under ~1000
compounds, and a plain Cholesky is both faster and easier to reason about than a
framework's optimiser loop. A GP also gives what later phases need and a random
forest cannot: *coherent* joint samples of the activity landscape, so a simulated
campaign explores one plausible world rather than a per-compound fantasy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

RDLogger.DisableLog("rdApp.*")

_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def featurize(smiles: list[str]) -> np.ndarray:
    """ECFP4 bit matrix, shape (n, 2048), float32.

    float32 halves the cost of the one large matrix product per dataset; the GP
    promotes its own submatrices to float64 before any Cholesky.
    """
    rows = np.zeros((len(smiles), 2048), dtype=np.float32)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        rows[i] = _GEN.GetFingerprintAsNumPy(m)
    return rows


def tanimoto(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tanimoto similarity matrix between binary feature matrices."""
    C = A @ B.T
    a = A.sum(1)[:, None]
    b = B.sum(1)[None, :]
    denom = a + b - C
    with np.errstate(divide="ignore", invalid="ignore"):
        K = np.where(denom > 0, C / denom, 0.0)
    return K


def cosine(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cosine similarity matrix. The dense-vector analogue of Tanimoto.

    Tanimoto is defined for binary fingerprints; a learned embedding is dense and real,
    so the natural counterpart is the Gram matrix of the L2-normalised rows. Positive
    semidefinite by construction, which the GP requires.
    """
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return np.clip(An @ Bn.T, -1.0, 1.0)


def rbf(A: np.ndarray, B: np.ndarray, lengthscale: float | None = None) -> np.ndarray:
    """Squared-exponential kernel, lengthscale by the median heuristic when unset.

    Included so that representation and kernel *form* can be separated. Comparing
    ECFP+Tanimoto against Mol-JEPA+cosine changes both at once; adding ECFP+RBF and
    Mol-JEPA+RBF makes it a 2x2 and tells you which of the two is doing the work.

    The lengthscale is not learned: ``TanimotoGP`` optimises signal and noise over a
    *precomputed* kernel, so anything inside the kernel has to be fixed first. The median
    pairwise distance is the standard choice and is computed on A alone, so train and
    test blocks of the same dataset share one lengthscale.
    """
    aa = (A * A).sum(1)[:, None]
    bb = (B * B).sum(1)[None, :]
    d2 = np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)
    if lengthscale is None:
        n = len(A)
        sub = A if n <= 2000 else A[np.linspace(0, n - 1, 2000).astype(int)]
        ss = (sub * sub).sum(1)
        md = np.maximum(ss[:, None] + ss[None, :] - 2.0 * (sub @ sub.T), 0.0)
        iu = np.triu_indices(len(sub), k=1)
        med = float(np.median(np.sqrt(md[iu])))
        lengthscale = med if med > 1e-9 else 1.0
    return np.exp(-d2 / (2.0 * lengthscale ** 2))


@dataclass
class TanimotoGP:
    """Exact GP regression with a Tanimoto kernel and standardised targets.

    Hyperparameters are the signal variance and the noise variance, fitted by
    marginal likelihood. The mean is the training mean, which for potency data
    is both a sane prior and what keeps extrapolation conservative: far from the
    data the posterior returns to the average compound, not to an optimistic one.
    """

    jitter: float = 1e-6
    log_signal: float = 0.0
    log_noise: float = -2.0
    _X: np.ndarray | None = field(default=None, repr=False)
    _y_mean: float = 0.0
    _y_std: float = 1.0
    _alpha: np.ndarray | None = field(default=None, repr=False)
    _chol: tuple | None = field(default=None, repr=False)

    # --- internals -----------------------------------------------------
    def _kernel_train(self, K: np.ndarray, log_signal: float, log_noise: float):
        n = K.shape[0]
        return np.exp(log_signal) * K + (np.exp(log_noise) + self.jitter) * np.eye(n)

    def _nll(self, theta: np.ndarray, K: np.ndarray, y: np.ndarray) -> float:
        Ky = self._kernel_train(K, theta[0], theta[1])
        try:
            c, low = cho_factor(Ky, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        alpha = cho_solve((c, low), y)
        logdet = 2.0 * np.sum(np.log(np.diag(c)))
        return float(0.5 * y @ alpha + 0.5 * logdet)

    # --- public API ----------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray, optimize: bool = True) -> "TanimotoGP":
        self._X = X
        return self.fit_k(tanimoto(X, X), y, optimize=optimize)

    def fit_k(
        self,
        K: np.ndarray,
        y: np.ndarray,
        optimize: bool = True,
        y_mean: float | None = None,
        y_std: float | None = None,
    ) -> "TanimotoGP":
        """Fit from a precomputed train-train Tanimoto submatrix.

        Campaigns refit every round over a growing subset of one fixed compound
        set, so the similarity matrix is computed once per dataset and sliced
        thereafter. This is the difference between the sweep taking minutes and
        taking hours; it changes nothing about the model.

        ``y_mean`` and ``y_std`` pin the standardisation instead of recomputing
        it from ``y``. Planning needs this. A fantasised dataset has a different
        spread for every draw, and since the signal variance is applied on the
        standardised scale, recomputing would make the prior variance in
        original units depend on which fantasy was drawn -- measured at 38%
        across draws. Batches whose fantasies happened to spread would get a
        wider posterior everywhere and so a higher next-round value, which is an
        optimizer's curse dressed as a modelling choice.
        """
        self._y_mean = float(np.mean(y)) if y_mean is None else float(y_mean)
        self._y_std = (float(np.std(y)) or 1.0) if y_std is None else float(y_std)
        yz = (y - self._y_mean) / self._y_std

        K = np.asarray(K, dtype=np.float64)
        if optimize and len(y) >= 8:
            res = minimize(
                self._nll,
                x0=np.array([self.log_signal, self.log_noise]),
                args=(K, yz),
                method="L-BFGS-B",
                bounds=[(-4.0, 4.0), (-7.0, 1.0)],
                options={"maxiter": 60},
            )
            if res.success or np.isfinite(res.fun):
                self.log_signal, self.log_noise = float(res.x[0]), float(res.x[1])

        Ky = self._kernel_train(K, self.log_signal, self.log_noise)
        c, low = cho_factor(Ky, lower=True)
        self._chol = (c, low)
        self._alpha = cho_solve((c, low), yz)
        return self

    def predict(self, Xs: np.ndarray, return_var: bool = True):
        """Posterior mean (and marginal variance) on the original target scale."""
        return self.predict_k(tanimoto(Xs, self._X), return_var=return_var)

    def predict_k(self, K_st: np.ndarray, return_var: bool = True):
        """Posterior from a precomputed (candidates x train) Tanimoto submatrix."""
        Ks = np.asarray(K_st, dtype=np.float64) * np.exp(self.log_signal)
        mu = Ks @ self._alpha
        mu = mu * self._y_std + self._y_mean
        if not return_var:
            return mu
        v = cho_solve(self._chol, Ks.T)
        # Tanimoto self-similarity is 1, so the prior variance at every
        # candidate is just the signal variance.
        kss = np.exp(self.log_signal) * np.ones(Ks.shape[0])
        var = np.maximum(kss - np.einsum("ij,ji->i", Ks, v), 1e-12)
        return mu, var * self._y_std**2

    def posterior_samples(
        self, Xs: np.ndarray, n_samples: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Joint samples of the activity landscape at ``Xs``, shape (n_samples, m).

        Joint — not per-compound — because a campaign simulated under independent
        draws explores a world where neighbouring analogues are uncorrelated,
        which is precisely the structure that makes molecular optimization work.
        """
        return self.posterior_samples_k(
            tanimoto(Xs, self._X), tanimoto(Xs, Xs), n_samples, rng
        )

    def posterior_covariance_k(self, K_st: np.ndarray, K_ss: np.ndarray):
        """Joint posterior mean and covariance over candidates, on the raw scale.

        Batch policies that reason about a set — rather than scoring compounds
        one at a time — need the off-diagonal terms: two analogues with high
        individual scores may carry almost the same information.
        """
        Ks = np.asarray(K_st, dtype=np.float64) * np.exp(self.log_signal)
        mu = Ks @ self._alpha
        v = cho_solve(self._chol, Ks.T)
        Kss = np.exp(self.log_signal) * np.asarray(K_ss, dtype=np.float64)
        cov = Kss - Ks @ v
        cov = 0.5 * (cov + cov.T) + 1e-6 * np.eye(Ks.shape[0])
        return mu * self._y_std + self._y_mean, cov * self._y_std**2

    def posterior_samples_k(
        self,
        K_st: np.ndarray,
        K_ss: np.ndarray,
        n_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Joint landscape samples from precomputed Tanimoto submatrices."""
        Ks = np.asarray(K_st, dtype=np.float64) * np.exp(self.log_signal)
        mu = Ks @ self._alpha
        v = cho_solve(self._chol, Ks.T)
        Kss = np.exp(self.log_signal) * np.asarray(K_ss, dtype=np.float64)
        cov = Kss - Ks @ v
        cov = 0.5 * (cov + cov.T) + 1e-6 * np.eye(Ks.shape[0])
        try:
            L = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(cov)
            L = V @ np.diag(np.sqrt(np.maximum(w, 1e-12)))
        z = rng.standard_normal((Ks.shape[0], n_samples))
        draws = (mu[:, None] + L @ z).T
        return draws * self._y_std + self._y_mean
