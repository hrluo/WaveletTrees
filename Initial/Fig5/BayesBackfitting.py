# --- add to / replace your existing BayesBackfitting class ---

from typing import List, Literal, Optional, Tuple
import numpy as np
import math
import matplotlib.pyplot as plt

class BayesBackfitting:
    """Back-fitting for an additive ensemble of image learners."""

    def __init__(
        self,
        base_regressor_class,
        image: np.ndarray,
        num_components: int = 5,
        *,
        # -------- NEW: per-tree shrinkage controls (all optional) --------
        shrinkage: Literal["none", "constant", "bart", "ridge"] = "none",
        learning_rate: float = 0.1,       # used if shrinkage == "constant"
        bart_k: float = 2.0,              # used if shrinkage == "bart" (≈ 1/(k*sqrt(m)))
        ridge_lambda: float = 0.0,        # used if shrinkage == "ridge" (LS when 0)
        clip_weight: Optional[float] = None,  # cap |w_t| if desired
        # -----------------------------------------------------------------
        **regressor_kwargs,
    ) -> None:
        self.image: np.ndarray = image.astype(float)
        self.global_mean: float = float(np.mean(self.image))

        self.num_components = int(num_components)
        self.regressor_kwargs = dict(regressor_kwargs)
        self.base_regressor_class = base_regressor_class

        self.regressors = [
            base_regressor_class(np.zeros_like(self.image), **self.regressor_kwargs)
            for _ in range(self.num_components)
        ]

        self.components: List[np.ndarray] = [
            np.zeros_like(self.image) for _ in range(self.num_components)
        ]
        self.fitted_image: np.ndarray = self.global_mean * np.ones_like(self.image)

        # NEW: store the scalar weight for each component (for inspection)
        self.tree_weights: List[float] = [1.0 for _ in range(self.num_components)]

        # Aggregated posterior samples of μ + Σ w_t g_t
        self.posterior_samples: List[np.ndarray] = []

        # Optional: per-component samples and structural (tree) snapshots
        self.component_samples: Optional[List[List[np.ndarray]]] = None
        self.structural_chains: Optional[List[List[object]]] = None

        # shrinkage config
        self.shrinkage = shrinkage
        self.learning_rate = float(learning_rate)
        self.bart_k = float(bart_k)
        self.ridge_lambda = float(ridge_lambda)
        self.clip_weight = clip_weight

    # ---------------------- fitting ----------------------
    def fit(
        self,
        num_backfit_iterations: int = 100,
        num_skip: int = 100, 
        store_every: int = 1,
        verbose: bool = True,
        record_components: bool = True,
        record_structure: bool = True,
    ) -> np.ndarray:
        """
        record_components:
            also store each component's (weighted) prediction w_t * g_t(x) every `store_every`
            into self.component_samples[t].
        record_structure:
            store a copy of each component's tree root (for structural UQ)
            every `store_every` iters into self.structural_chains[t].
            (Works when base_regressor is BayesianUHCart or exposes a .root.)
        """
        if record_components and self.component_samples is None:
            self.component_samples = [[] for _ in range(self.num_components)]
        if record_structure and self.structural_chains is None:
            self.structural_chains = [[] for _ in range(self.num_components)]

        partial = self.image - self.global_mean - np.sum(self.components, axis=0)

        for outer in range(num_backfit_iterations + num_skip):
            if verbose and (outer % 10 == 0) and outer < num_skip:
                print(f"Back-fit skip iteration {outer + 1}/{num_skip}")
            if verbose and (outer % 10 == 0) and outer >= num_skip:
                print(f"Back-fit keep iteration {outer + 1 - num_skip}/{num_backfit_iterations}")

            for t in range(self.num_components):
                # Remove current component from residual
                partial = partial + self.components[t]

                # One local MCMC/MH step for the base regressor on the current residual
                reg = self.regressors[t]
                self._one_step_for_regressor(reg, residual_image=partial)

                # Predict this component (raw, unscaled)
                raw = self._align_to_image_shape(self._predict_from_regressor(reg, use_map=False))

                # -------- NEW: compute per-tree shrinkage weight w_t --------
                w = self._compute_tree_weight(t, raw, partial)
                self.tree_weights[t] = w

                # Store the **shrunken** component and update residual
                self.components[t] = w * raw
                partial = partial - self.components[t]
                # ----------------------------------------------------------------

                if record_structure and hasattr(reg, "root") and self.structural_chains is not None:
                    self.structural_chains[t].append(reg.copy_tree(reg.root))

            if store_every > 0 and (outer % store_every == 0) and outer >= num_skip:
                fitted_image = self.global_mean + np.sum(self.components, axis=0)
                self.posterior_samples.append(fitted_image)
                if record_components and self.component_samples is not None:
                    for t in range(self.num_components):
                        self.component_samples[t].append(self.components[t].copy())

        self.fitted_image = np.mean(self.posterior_samples, axis=0)
        return self.fitted_image

    # -------- NEW: per-tree weight (shrinkage) computation --------
    def _compute_tree_weight(self, t: int, g: np.ndarray, residual: np.ndarray) -> float:
        """Return w_t for component t given raw prediction g and current residual R."""
        mode = self.shrinkage
        if mode == "none":
            return 1.0
        if mode == "constant":
            return float(self.learning_rate)
        if mode == "bart":
            # simple BART-like global shrinkage: ~1/(k*sqrt(m))
            return 1.0 / (self.bart_k * math.sqrt(max(1, self.num_components)))

        # "ridge" (includes unpenalized LS when ridge_lambda == 0)
        # w* = <R,g> / (||g||^2 + λ)
        Rg = float(np.sum(residual * g))
        gg = float(np.sum(g * g))
        denom = gg + float(self.ridge_lambda)
        w = 0.0 if denom <= 0.0 else (Rg / denom)

        if self.clip_weight is not None:
            M = float(self.clip_weight)
            w = max(-M, min(M, w))
        return w
    # ---------------------------------------------------------------

    # ---------------- one-step update ----------------
    def _one_step_for_regressor(self, reg, residual_image: np.ndarray) -> None:
        if hasattr(reg, "single_step_proposal_backfitting"):
            reg.single_step_proposal_backfitting(residual_image=residual_image)
            return

        # Fallback for BayesianUHCart internals
        if not all(hasattr(reg, attr) for attr in ("_propose_local_change", "copy_tree")):
            raise AttributeError(
                "Base regressor must implement either "
                "`single_step_proposal_backfitting` or UH-CART internals."
            )
        reg.image = residual_image
        proposed, log_MH, move, key, depth = reg._propose_local_change(reg.root)

        if key is not None and hasattr(reg, "node_proposals"):
            reg.node_proposals[key] += 1

        accept = (np.log(np.random.random() + 1e-16) < log_MH)
        if accept:
            reg.root = reg.copy_tree(proposed)
            if key is not None and hasattr(reg, "node_accepts"):
                reg.node_accepts[key] += 1

        if hasattr(reg, "was_accepted"): reg.was_accepted.append(bool(accept))
        if hasattr(reg, "proposed_move"): reg.proposed_move.append(move)

    # ---------------- predictions ----------------
    def _predict_from_regressor(self, reg, use_map: bool = False) -> np.ndarray:
        if hasattr(reg, "reconstruct_image"):
            return reg.reconstruct_image(use_map=use_map)
        if hasattr(reg, "reconstruct_uh"):
            return reg.reconstruct_uh()
        raise AttributeError("Base regressor must provide `reconstruct_image` or `reconstruct_uh`.")

    def _align_to_image_shape(self, arr: np.ndarray) -> np.ndarray:
        if arr.shape == self.image.shape:
            return arr
        if arr.ndim == 2 and self.image.ndim == 3 and arr.shape == self.image.shape[:2]:
            return np.broadcast_to(arr[..., None], self.image.shape).astype(float)
        if arr.ndim == 3 and self.image.ndim == 2 and arr.shape[:2] == self.image.shape:
            return arr.mean(axis=2)
        raise ValueError(f"Cannot align prediction {arr.shape} -> {self.image.shape}")

    def predict(self) -> np.ndarray:
        return self.fitted_image

    # ---------------- pixelwise uncertainty (sum) ----------------
    def posterior_image_summary(
        self,
        burnin_frac: float = 0.5,
        thin: int = 1,
        quantiles: Tuple[float, float] = (0.025, 0.975),
        dtype: Optional[np.dtype] = None,
    ):
        """Pixelwise mean, std, and credible interval for μ + Σ w_t g_t."""
        if not self.posterior_samples:
            raise RuntimeError("No posterior samples. Call fit() with store_every>0.")

        start = int(len(self.posterior_samples) * burnin_frac)
        seq = self.posterior_samples[start::max(1, thin)]
        stack = np.stack(seq, axis=0)
        if dtype is not None:
            stack = stack.astype(dtype, copy=False)

        mean = stack.mean(axis=0)
        std  = stack.std(axis=0)
        qlo  = np.quantile(stack, quantiles[0], axis=0)
        qhi  = np.quantile(stack, quantiles[1], axis=0)
        return {"mean": mean, "std": std, "qlo": qlo, "qhi": qhi}

    # ---------------- per-component uncertainty (optional) ----------------
    def posterior_component_summary(
        self,
        component_index: int,
        burnin_frac: float = 0.5,
        thin: int = 1,
        quantiles: Tuple[float, float] = (0.025, 0.975),
    ):
        """Pixelwise mean/std/CI for a single component w_t g_t, if recorded."""
        if self.component_samples is None:
            raise RuntimeError("No component samples recorded. Re-run fit(record_components=True).")
        if not (0 <= component_index < self.num_components):
            raise IndexError("component_index out of range.")

        samples = self.component_samples[component_index]
        if not samples:
            raise RuntimeError("No samples for that component. Increase iterations or adjust store_every.")

        start = int(len(samples) * burnin_frac)
        seq = samples[start::max(1, thin)]
        stack = np.stack(seq, axis=0)

        return {
            "mean": stack.mean(axis=0),
            "std":  stack.std(axis=0),
            "qlo":  np.quantile(stack, quantiles[0], axis=0),
            "qhi":  np.quantile(stack, quantiles[1], axis=0),
        }

    # ---------------- structural uncertainty (optional) ----------------
    def ensemble_split_heatmaps(
        self,
        burnin_frac: float = 0.5,
        thin: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Aggregate horizontal/vertical split probabilities across *all components*
        and all recorded trees.
        Returns (H, V), shapes:
            H: (n_rows-1, n_cols) probability of a horizontal boundary (r, r+1)
            V: (n_rows, n_cols-1) probability of a vertical boundary (c, c+1)
        """
        if self.structural_chains is None:
            raise RuntimeError("No structural samples. Re-run fit(record_structure=True).")

        H = np.zeros((self.image.shape[0] - 1, self.image.shape[1]), dtype=float)
        V = np.zeros((self.image.shape[0], self.image.shape[1] - 1), dtype=float)
        total = 0

        for t in range(self.num_components):
            trees = self.structural_chains[t]
            start = int(len(trees) * burnin_frac)
            for root in trees[start::max(1, thin)]:
                total += 1
                stack = [root]
                while stack:
                    nd = stack.pop()
                    if getattr(nd, "is_leaf", True) or (nd.split_dim is None):
                        continue
                    r0, r1, c0, c1 = nd.row_start, nd.row_end, nd.col_start, nd.col_end
                    if nd.split_dim == 1:
                        rr = nd.split_loc - 1
                        if 0 <= rr < H.shape[0]:
                            H[rr, c0:c1] += 1.0
                    else:
                        cc = nd.split_loc - 1
                        if 0 <= cc < V.shape[1]:
                            V[r0:r1, cc] += 1.0
                    stack.extend(nd.children)

        if total > 0:
            H /= total
            V /= total
        return H, V

    def ensemble_expected_leaf_area(
        self,
        burnin_frac: float = 0.5,
        thin: int = 1,
    ) -> np.ndarray:
        """
        Posterior expectation (across components + samples) of the leaf area
        covering each pixel. Larger => smoother regions favored there.
        """
        if self.structural_chains is None:
            raise RuntimeError("No structural samples. Re-run fit(record_structure=True).")

        A = np.zeros(self.image.shape[:2], dtype=float)
        total = 0
        for t in range(self.num_components):
            trees = self.structural_chains[t]
            start = int(len(trees) * burnin_frac)
            for root in trees[start::max(1, thin)]:
                total += 1
                stack = [root]
                while stack:
                    nd = stack.pop()
                    if getattr(nd, "is_leaf", True):
                        r0, r1, c0, c1 = nd.row_start, nd.row_end, nd.col_start, nd.col_end
                        A[r0:r1, c0:c1] += (r1 - r0) * (c1 - c0)
                    else:
                        stack.extend(nd.children)
        if total > 0:
            A /= total
        return A

    # ---------------- (optional) visual helpers ----------------
    def visualize_posterior_summary(
        self,
        depth_index: int = 0,
        confidence: float = 0.95,
    ) -> None:
        if not self.posterior_samples:
            raise RuntimeError("Call fit() first with store_every>0.")
        s = self.posterior_image_summary()
        mean, std = s["mean"], s["std"]
        alpha = (1.0 - confidence) * 100.0 / 2.0
        lo = np.percentile(np.stack(self.posterior_samples), alpha, axis=0)
        hi = np.percentile(np.stack(self.posterior_samples), 100.0 - alpha, axis=0)
        width = hi - lo

        def slicer(arr): return arr[:, :, depth_index] if arr.ndim == 3 else arr

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        im0 = axes[0].imshow(slicer(mean), cmap="gray");  axes[0].set_title("Posterior mean"); axes[0].axis("off"); plt.colorbar(im0, ax=axes[0], fraction=0.046)
        im1 = axes[1].imshow(slicer(std),  cmap="hot");   axes[1].set_title("Posterior σ");    axes[1].axis("off"); plt.colorbar(im1, ax=axes[1], fraction=0.046)
        im2 = axes[2].imshow(slicer(width),cmap="magma"); axes[2].set_title(f"{int(confidence*100)}% width"); axes[2].axis("off"); plt.colorbar(im2, ax=axes[2], fraction=0.046)
        plt.tight_layout(); plt.show()
