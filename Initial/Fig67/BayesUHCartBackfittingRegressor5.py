# ------------------------------------------------------------
# Backfitting regressor built from BayesianUHCart + BayesBackfitting
# ------------------------------------------------------------
from typing import Literal, Optional, Dict, Any, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
from BayesianUHCart5 import *
from BayesBackfitting5 import *

# Assumes these are already defined/imported in your session:
# - BayesianUHCart
# - BayesBackfitting (the revised version with shrinkage controls)

class BayesUHCartBackfittingRegressor:
    """Convenience wrapper around BayesBackfitting using BayesianUHCart as base."""

    def __init__(
        self,
        image: np.ndarray,
        num_components: int = 5,
        *,
        likelihood: Literal["laplace", "spike_slab"] = "laplace",
        cart_kwargs: Optional[Dict[str, Any]] = None,
        # ---- NEW: pass-through shrinkage controls for the backfitter ----
        shrinkage: Literal["none", "constant", "bart", "ridge"] = "none",
        learning_rate: float = 0.01,   # for "constant"
        bart_k: float = 0.01,          # for "bart" (≈ 1/(k*sqrt(m)))
        ridge_lambda: float = 0.1,    # for "ridge" (LS when 0)
        clip_weight: Optional[float] = None,  # cap |w_t|
    ) -> None:
        """
        Parameters
        ----------
        image : np.ndarray
            2-D grayscale or 3-D tensor to denoise.
        num_components : int
            Number of additive components in the ensemble.
        likelihood : {"laplace","spike_slab"}
            UH detail likelihood used by each component learner.
        cart_kwargs : dict
            Extra kwargs forwarded to BayesianUHCart (e.g., alpha, beta,
            min_pixels_per_leaf, balanced, pi, tau_mult, laplace_scale_mult).
        shrinkage : {"none","constant","bart","ridge"}
            Per-tree scale applied inside the backfitter to curb residual chasing.
        learning_rate, bart_k, ridge_lambda, clip_weight :
            Hyper-parameters for the chosen shrinkage mode.
        """
        cart_kwargs = dict(cart_kwargs or {})
        cart_kwargs.setdefault("likelihood", likelihood)

        # Instantiate the backfitter with shrinkage controls + CART kwargs
        self.backfit = BayesBackfitting(
            base_regressor_class=BayesianUHCart,
            image=image.astype(float),
            num_components=num_components,
            shrinkage=shrinkage,
            learning_rate=learning_rate,
            bart_k=bart_k,
            ridge_lambda=ridge_lambda,
            clip_weight=clip_weight, 
            **cart_kwargs,
        )

    # ---- API passthroughs -------------------------------------------------
    def fit(
        self,
        num_backfit_iterations: int = 100,
        num_skip: int = 100,
        store_every: int = 1,
        verbose: bool = True,
        record_components: bool = False,
        record_structure: bool = False,
    ) -> np.ndarray:
        """
        Run backfitting. Use `record_components=True` / `record_structure=True`
        to save per-component samples and tree snapshots.
        """
        return self.backfit.fit(
            num_backfit_iterations=num_backfit_iterations,
            num_skip=num_skip,
            store_every=store_every,
            verbose=verbose,
            record_components=record_components,
            record_structure=record_structure,
        )

    def predict(self) -> np.ndarray:
        """Return the current fitted image (posterior mean over stored samples)."""
        return self.backfit.predict()

    def posterior_image_summary(
        self,
        burnin_frac: float = 0.5,
        thin: int = 1,
        quantiles: Tuple[float, float] = (0.025, 0.975),
        dtype: Optional[np.dtype] = None,
    ):
        """Pixelwise mean, std, and credible interval for μ + Σ w_t g_t."""
        return self.backfit.posterior_image_summary(
            burnin_frac=burnin_frac, thin=thin, quantiles=quantiles, dtype=dtype
        )

    def visualize_posterior_summary(self, **kwargs) -> None:
        """Convenience plot: posterior mean / std / CI width."""
        return self.backfit.visualize_posterior_summary(**kwargs)

    # ---------------- Optional helpers / fallbacks ----------------
    def component_attributions(
        self,
        baseline: Literal["zero", "mean"] = "zero",
        reduction: Literal["sum_abs", "l2", "none"] = "sum_abs",
    ):
        """
        If BayesBackfitting implements component_attributions, delegate to it.
        Otherwise, compute a simple fallback from the (weighted) components:
          - reduction="none": returns the list of component images [w_t g_t]
          - reduction in {"sum_abs","l2"}: returns a 1D array of per-component scores
        The baseline only affects presentation and is ignored in the fallback,
        since components are already centered by construction.
        """
        bf = self.backfit
        if hasattr(bf, "component_attributions"):
            return bf.component_attributions(baseline=baseline, reduction=reduction)

        comps: List[np.ndarray] = getattr(bf, "components", [])
        if reduction == "none":
            return comps
        scores = []
        if reduction == "sum_abs":
            for c in comps:
                scores.append(float(np.sum(np.abs(c))))
        elif reduction == "l2":
            for c in comps:
                scores.append(float(np.sqrt(np.sum(c * c))))
        else:
            raise ValueError("reduction must be one of {'sum_abs','l2','none'}")
        return np.array(scores, dtype=float)

    def visualize_components(self, **kwargs) -> None:
        """Delegate to backfitter if available; otherwise, show a simple grid."""
        bf = self.backfit
        if hasattr(bf, "visualize_components"):
            return bf.visualize_components(**kwargs)

        comps: List[np.ndarray] = getattr(bf, "components", [])
        if not comps:
            raise RuntimeError("No components to visualize. Call fit() first.")
        n = len(comps)
        cols = min(5, n)
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
        axes = np.atleast_1d(axes).ravel()
        for i, ax in enumerate(axes):
            ax.axis("off")
            if i < n:
                img = comps[i]
                ax.imshow(img if img.ndim == 2 else img[..., 0], cmap="gray")
                w = getattr(bf, "tree_weights", [1.0] * n)[i]
                ax.set_title(f"Comp {i+1}  w={w:.3g}")
        plt.tight_layout(); plt.show()

    def visualize_component_attributions(self, **kwargs) -> None:
        """Delegate to backfitter if available; otherwise, bar-plot fallback."""
        bf = self.backfit
        if hasattr(bf, "visualize_component_attributions"):
            return bf.visualize_component_attributions(**kwargs)

        scores = self.component_attributions(reduction="l2")
        fig, ax = plt.subplots(1, 1, figsize=(max(4, 0.25 * len(scores) + 2), 3))
        ax.bar(np.arange(len(scores)), scores)
        ax.set_title("Component attributions (L2)"); ax.set_xlabel("Component"); ax.set_ylabel("Score")
        plt.tight_layout(); plt.show()

    # ---------------- Convenience accessors ----------------
    @property
    def components(self) -> List[np.ndarray]:
        """List of the current (weighted) component images [w_t g_t]."""
        return self.backfit.components

    @property
    def tree_weights(self) -> List[float]:
        """Per-component scalar weights w_t."""
        return getattr(self.backfit, "tree_weights", [1.0] * self.backfit.num_components)

    @property
    def regressors(self) -> List[Any]:
        """Underlying base regressors (e.g., UH-CART instances)."""
        return self.backfit.regressors
