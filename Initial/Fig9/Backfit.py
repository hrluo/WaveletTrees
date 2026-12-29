from __future__ import annotations

from typing import List, Tuple, Literal

import math
import random

import numpy as np
import matplotlib.pyplot as plt

class BayesImageBackfitter:
    """
    Bayesian back-fitting with posterior sampling and uncertainty quantification.

    Each iteration cycles through all components, sampling from the posterior
    of each given the residual from others (Gibbs-style).
    Now fully supports 2-D images *and* 3-D tensors (row, col, depth).
    """
    def __init__(
        self,
        base_regressor,
        image,
        num_components=5,
        show_progress=True,
        **regressor_kwargs
    ):
        self.base_regressor  = base_regressor
        self.image           = image.copy()
        self.num_components  = num_components
        self.regressor_kwargs = regressor_kwargs
        self.show_progress   = show_progress

        # -----------------------------------------------------------------
        # broadcast scalar mean to match dimensionality (H,W[,D])
        # -----------------------------------------------------------------
        self.global_mean  = np.mean(self.image)
        self.components   = [np.zeros_like(self.image) for _ in range(num_components)]
        self.regressors   = [None] * num_components
        self.fitted_image = np.full_like(self.image, self.global_mean, dtype=float)

        # posterior_samples shape:
        #   (iteration, component, ...) where ... = image.shape
        self.posterior_samples = None

    # ---------------------------------------------------------------------
    # Main Gibbs loop
    # ---------------------------------------------------------------------
    def fit(self, num_backfit_iterations=10):
        """
        Perform Bayesian back-fitting for a fixed number of iterations.

        Args
        ----
        num_backfit_iterations : int
            Number of full Gibbs sweeps.
        """
        # allocate sample store
        self.posterior_samples = np.zeros(
            (num_backfit_iterations, self.num_components) + self.image.shape,
            dtype=float
        )

        for t in range(num_backfit_iterations):
            if self.show_progress:
                print(f"\nBayesian back-fitting sweep {t+1}/{num_backfit_iterations}")

            for j in range(self.num_components):
                # ----------------------------------------------------------
                # (a) current residual (exclude component j)
                # ----------------------------------------------------------
                residual = self.image - self.global_mean - np.sum(
                    [self.components[k] for k in range(self.num_components) if k != j],
                    axis=0
                )

                # ----------------------------------------------------------
                # (b) fit base model to residual & draw MAP reconstruction
                # ----------------------------------------------------------
                reg = self.base_regressor(residual, **self.regressor_kwargs)
                reg.run_mcmc()

                self.components[j] = reg.reconstruct_image(use_map=True)
                self.regressors[j] = reg

                # ----------------------------------------------------------
                # (c) store sample for this sweep/component
                # ----------------------------------------------------------
                self.posterior_samples[t, j] = self.components[j]

            # --------------------------------------------------------------
            # (d) update overall fitted image
            # --------------------------------------------------------------
            self.fitted_image = self.global_mean + np.sum(self.components, axis=0)

        return self.fitted_image

    # ---------------------------------------------------------------------
    # Convenience wrappers
    # ---------------------------------------------------------------------
    def predict(self):
        """Return the current fitted image / tensor."""
        return self.fitted_image

    def compute_posterior_intervals(self, confidence=0.95):
        """
        Pixel-wise posterior mean, std, and symmetric credible interval.

        Returns
        -------
        mean   : np.ndarray  (same shape as image)
        std    : np.ndarray
        lower  : np.ndarray
        upper  : np.ndarray
        """
        if self.posterior_samples is None or self.posterior_samples.shape[0] == 0:
            raise ValueError("No posterior samples found. Run fit() first.")

        # summed_samples shape: (iteration, H, W[, D])
        summed_samples = self.posterior_samples.sum(axis=1) + self.global_mean

        mean  = summed_samples.mean(axis=0)
        std   = summed_samples.std(axis=0)

        alpha = (1.0 - confidence) * 100.0 / 2.0
        lower = np.percentile(summed_samples, q=alpha,           axis=0)
        upper = np.percentile(summed_samples, q=100.0 - alpha,   axis=0)

        return mean, std, lower, upper

    def visualize_uncertainty(self, confidence=0.95, depth_index=0):
        """
        Visualise posterior mean / std / CI width for **one frame**.

        Parameters
        ----------
        confidence  : float   (0 < confidence < 1)
        depth_index : int
            Which depth slice to show for 3-D tensors.  Ignored for 2-D.
        """
        if self.posterior_samples is None:
            raise ValueError("No posterior samples found. Run fit() first.")

        mean, std, lower, upper = self.compute_posterior_intervals(confidence)
        interval_width = upper - lower

        # pick 2-D slice to plot
        if mean.ndim == 3:
            m2, s2, w2 = mean[:, :, depth_index], \
                         std[:, :, depth_index],  \
                         interval_width[:, :, depth_index]
        else:  # image is already 2-D
            m2, s2, w2 = mean, std, interval_width

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        im0 = axes[0].imshow(m2, cmap='gray')
        axes[0].set_title("Posterior Mean")
        axes[0].axis('off')
        fig.colorbar(im0, ax=axes[0], fraction=0.046)

        im1 = axes[1].imshow(s2, cmap='hot')
        axes[1].set_title("Posterior Std Dev")
        axes[1].axis('off')
        fig.colorbar(im1, ax=axes[1], fraction=0.046)

        im2 = axes[2].imshow(w2, cmap='magma')
        axes[2].set_title("Credible Interval Width")
        axes[2].axis('off')
        fig.colorbar(im2, ax=axes[2], fraction=0.046)

        fig.suptitle("Bayesian Posterior Summary", fontsize=16)
        plt.tight_layout()
        plt.show()

# bayes_image_backfitter_linero_tensor.py
"""Bayesian image / video denoising using Linero-style BART back-fitting.

This file is **identical in spirit** to the 2-D original, but now supports a
3-D tensor (row × col × depth) throughout.  All unchanged lines are reproduced
verbatim; edits are shown in place.  The algorithm still performs **one**
Metropolis–Hastings proposal per tree per outer iteration via
`single_step_proposal_backfitting`, exactly as in Linero (2022)."""




class BayesImageBackfitterLinero:  # pylint: disable=too-many-instance-attributes
    """Linero-style back-fitting for an additive ensemble of image/video learners.

    Parameters
    ----------
    base_regressor_class
        A class exposing `single_step_proposal_backfitting(residual_image)` and
        `reconstruct_image(use_map=False)`.
    image
        2-D grayscale image **or** 3-D tensor (row, col, depth) to denoise.
    num_components
        Number *T* of additive learners in the ensemble.
    **regressor_kwargs
        Forwarded verbatim to `base_regressor_class`.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(  # noqa: D401
        self,
        base_regressor_class,
        image: np.ndarray,
        num_components: int = 5,
        **regressor_kwargs,
    ) -> None:
        # -----------------------------------------------------------------
        # Accept both 2-D and 3-D; **no dimensionality reduction** here.
        # -----------------------------------------------------------------
        self.image: np.ndarray = image.astype(float)
        self.global_mean: float = float(np.mean(self.image))

        # ensemble
        self.num_components = num_components
        self.regressor_kwargs = regressor_kwargs
        self.base_regressor_class = base_regressor_class

        # learners & state
        self.regressors = [
            base_regressor_class(np.zeros_like(self.image), **regressor_kwargs)
            for _ in range(num_components)
        ]
        self.components: List[np.ndarray] = [
            np.zeros_like(self.image) for _ in range(num_components)
        ]
        self.fitted_image: np.ndarray = self.global_mean * np.ones_like(self.image)

        # MCMC history (sum prediction only, to keep memory bounded)
        self.posterior_samples: List[np.ndarray] = []

    # ------------------------------------------------------------------
    # Fitting – Algorithm 1 of Linero (2022)
    # ------------------------------------------------------------------
    def fit(
        self,
        num_backfit_iterations: int = 100,
        store_every: int = 1,
    ) -> np.ndarray:
        """Run outer back-fitting loop and return the final fitted tensor."""

        print_every = 10 if num_backfit_iterations >= 100 else (num_backfit_iterations // 10)
        partial = self.image - self.global_mean - np.sum(self.components, axis=0)
        n_not_accepted_move = 0  # for debugging
        for outer in range(num_backfit_iterations):
            n_not_accepted_move_per_iter = 0  # for debugging
            if outer % print_every == 0:
                print(f"Linero back-fit iteration {outer + 1}/{num_backfit_iterations}")

            for t in range(self.num_components):
                # (1) residual excluding component t
                partial = partial + self.components[t]

                # (2) one MH proposal on that residual
                reg = self.regressors[t]
                accepted, _ = reg.single_step_proposal_backfitting(residual_image=partial)

                # (3) refresh component prediction (current, not MAP)
                if accepted:
                    self.components[t] = reg.reconstruct_image(use_map=False)  
                else:
                    n_not_accepted_move += 1
                    n_not_accepted_move_per_iter += 1
                partial = partial - self.components[t]

            if outer % store_every == 0:
                # (4) aggregate ensemble prediction
                self.fitted_image = self.global_mean + np.sum(self.components, axis=0)
                self.posterior_samples.append(self.fitted_image.copy())        
            print(f"[{outer+1}/{num_backfit_iterations}] number of moves that were not accepted: {n_not_accepted_move_per_iter} of {self.num_components} total estimators")

        print(f"number of moves that were not accepted: {n_not_accepted_move} of {num_backfit_iterations * self.num_components} total proposed moves")
        self.fitted_image = self.global_mean + np.sum(self.components, axis=0)
        return self.fitted_image

    # ------------------------------------------------------------------
    # Prediction helpers
    # ------------------------------------------------------------------
    def predict(self) -> np.ndarray:  # noqa: D401 – simple alias
        """Return the current fitted tensor (μ + Σ g_t)."""
        return self.fitted_image
    
    def predict_tail_iterations(self, n_tail=1) -> np.ndarray:  # noqa: D401 – simple alias
        """Return the fitted tensor using the last n_tail backfitting iterations."""
        return self.global_mean + np.sum(self.components[-n_tail:], axis=0)

    # ------------------------------------------------------------------
    # Integrated-Gradient style component attribution
    # ------------------------------------------------------------------
    def component_attributions(
        self,
        baseline: Literal["zero", "mean"] = "zero",
        reduction: Literal["sum_abs", "l2", "none"] = "sum_abs",
    ) -> List[float | np.ndarray]:
        """Return importance score for each component."""
        x0 = 0.0 if baseline == "zero" else self.global_mean

        attributions: List[float | np.ndarray] = []
        for comp in self.components:
            ig = comp - x0  # exact IG in linear case
            if reduction == "sum_abs":
                attributions.append(float(np.sum(np.abs(ig))))
            elif reduction == "l2":
                attributions.append(float(np.sum(ig ** 2)))
            elif reduction == "none":
                attributions.append(ig)
            else:  # pragma: no cover
                raise ValueError("reduction must be 'sum_abs', 'l2', or 'none'")
        return attributions

    # ------------------------------------------------------------------
    # Visualisation helpers
    # ------------------------------------------------------------------
    def _prepare_slice(self, arr: np.ndarray, depth_index: int = 0) -> np.ndarray:
        """Return a 2-D slice for plotting if `arr` is 3-D; else return unchanged."""
        return arr[:, :, depth_index] if arr.ndim == 3 else arr

    def visualize_posterior_summary(
        self,
        depth_index: int = 0,
        confidence: float = 0.95,
    ) -> None:
        """3-panel plot: posterior mean, std, and interval width for one slice."""
        if not self.posterior_samples:
            raise RuntimeError("Call fit() first or provide posterior samples.")

        samples = np.stack(self.posterior_samples, axis=0)
        mean   = samples.mean(axis=0)
        std    = samples.std(axis=0)
        alpha  = (1.0 - confidence) * 100.0 / 2.0
        lower  = np.percentile(samples, alpha,           axis=0)
        upper  = np.percentile(samples, 100.0 - alpha,   axis=0)
        width  = upper - lower

        m2 = self._prepare_slice(mean,  depth_index)
        s2 = self._prepare_slice(std,   depth_index)
        w2 = self._prepare_slice(width, depth_index)

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        im0 = axes[0].imshow(m2, cmap="gray")
        axes[0].set_title("Posterior mean")
        axes[0].axis("off")
        fig.colorbar(im0, ax=axes[0], fraction=0.046)

        im1 = axes[1].imshow(s2, cmap="hot")
        axes[1].set_title("Posterior σ")
        axes[1].axis("off")
        fig.colorbar(im1, ax=axes[1], fraction=0.046)

        im2 = axes[2].imshow(w2, cmap="magma")
        axes[2].set_title(f"{int(confidence*100)} % interval width")
        axes[2].axis("off")
        fig.colorbar(im2, ax=axes[2], fraction=0.046)

        fig.suptitle("Bayesian posterior summary (per pixel)", fontsize=16)
        plt.tight_layout()
        plt.show()

    def visualize_component_attributions(
        self,
        baseline: Literal["zero", "mean"] = "zero",
        top_k: int | None = 5,
    ) -> None:
        """Bar-plot of the *k* most influential components."""
        scores = self.component_attributions(baseline=baseline, reduction="sum_abs")
        idx_sorted = np.argsort(scores)[::-1]
        if top_k is not None:
            idx_sorted = idx_sorted[:top_k]

        plt.figure(figsize=(6, 4))
        plt.bar(range(len(idx_sorted)), [scores[i] for i in idx_sorted])
        plt.xticks(range(len(idx_sorted)), [f"g_{i}" for i in idx_sorted])
        plt.ylabel("|IG|₁ score")
        plt.title("Most influential additive components")
        plt.show()

    def visualize_components(
        self,
        cols: int = 5,
        depth_index: int = 0,
        cmap: str = "bwr",
    ) -> None:
        """Plot each component g_t(x) as its own heat-map (single slice if 3-D)."""
        n = self.num_components
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
        axes = np.atleast_1d(axes).flatten()

        # min / max over *slice* value range for colour consistency
        vmin = min(self._prepare_slice(c, depth_index).min() for c in self.components)
        vmax = max(self._prepare_slice(c, depth_index).max() for c in self.components)

        for k, comp in enumerate(self.components):
            ax = axes[k]
            im = ax.imshow(self._prepare_slice(comp, depth_index), cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f"Comp {k}")
            ax.axis("off")

        for k in range(n, rows * cols):
            axes[k].axis("off")

        fig.colorbar(im, ax=axes[:n], fraction=0.025)
        fig.suptitle(f"Additive component predictions (depth={depth_index})")
        plt.show()
