import numpy as np
import math
import random
from scipy.stats import beta, norm
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import deque

################################################################################
# Node structure
################################################################################

class Node:
    """
    Represents a node (subregion) in the unbalanced Haar partition tree:
      row   range: [row_start,   row_end)
      col   range: [col_start,   col_end)
      depth range: [depth_start, depth_end)

    Attributes:
        is_leaf:    True if this node is not split further
        split_dim:  Which dimension is used to split?
                    (1 = row, 2 = col, 3 = depth)
        split_loc:  The 'global' coordinate for the boundary
        children:   List of child nodes (2 children if internal, else [])
    """
    __slots__ = (
        "row_start", "row_end",
        "col_start", "col_end",
        "depth_start", "depth_end",
        "split_dim", "split_loc",
        "children", "is_leaf", "eta"
    )

    def __init__(self,
                 row_start,   row_end,
                 col_start,   col_end,
                 depth_start, depth_end):
        self.row_start   = row_start
        self.row_end     = row_end
        self.col_start   = col_start
        self.col_end     = col_end
        self.depth_start = depth_start
        self.depth_end   = depth_end

        self.split_dim = None
        self.split_loc = None
        self.is_leaf   = True
        self.children  = []
        self.eta       = None  # node-specific prune probability

    # geometric helpers --------------------------------------------------
    def height(self):
        return self.row_end - self.row_start

    def width(self):
        return self.col_end - self.col_start

    def depth(self):
        return self.depth_end - self.depth_start

    def area(self):
        """Voxel count (rows × cols × depth)."""
        return self.height() * self.width() * self.depth()

    def __repr__(self):
        return (f"Node(r=[{self.row_start},{self.row_end}), "
                f"c=[{self.col_start},{self.col_end}), "
                f"d=[{self.depth_start},{self.depth_end}), "
                f"leaf={self.is_leaf}, "
                f"eta={self.eta}, "
                f"dim={self.split_dim}, loc={self.split_loc})")


################################################################################
# Bayesian Unbalanced Haar Partitioning Class – 3-D version
################################################################################

class BayesImagePartitionerUH_localeta:
    """
    A fully Bayesian unbalanced-Haar (UH) partitioning approach for a single
    **image** (2-D array) *or* **video cube** (3-D tensor, rows×cols×depth).
    If a 2-D array is supplied it is promoted to depth = 1, so legacy calls
    remain valid.

    The class supplies:
        • MCMC sampling over partitions + node–wise prune probabilities η  
        • MAP partition extraction  
        • Wavelet-style reconstruction from a chosen partition  
        • Convenient visualisers and single-step proposals for back-fitting
    """

    # -------------------------------------------------------------------------
    # Constructor
    # -------------------------------------------------------------------------
    def __init__(self,
                 image,
                 max_level=None,
                 alpha_eta=1.0,
                 beta_eta=1.0,
                 global_noise_level=None,
                 num_mcmc_samples=500,
                 seed=42):
        """
        Parameters
        ----------
        image : np.ndarray
            2-D grayscale image or 3-D tensor (row, col, depth / time).
        max_level : int or None
            Maximum tree depth.  If None, use a heuristic log_2(rows)+log_2(cols)+log_2(depth).
        alpha_eta, beta_eta : float
            Hyper-parameters of the Beta prior for each node’s prune probability η.
        global_noise_level : float or None
            If None, estimate \sigma from local differences.  Otherwise use the value supplied.
        num_mcmc_samples : int
            Total number of MCMC iterations in `run_mcmc`.
        seed : int
            RNG seed for reproducibility.
        """
        # -- promote 2-D to (row, col, 1) ----------------------------------
        if image.ndim == 2:
            image = image[:, :, np.newaxis]
        if image.ndim != 3:
            raise ValueError("Input must be a 2-D image or 3-D tensor (row, col, depth).")

        self.image = image
        self.n_rows, self.n_cols, self.n_depth = image.shape
        self.n = self.n_rows * self.n_cols * self.n_depth

        # -- maximum tree level --------------------------------------------
        if max_level is None:
            self.max_level = int(
                math.log2(self.n_rows) +
                math.log2(self.n_cols) +
                math.log2(self.n_depth)
            )
        else:
            self.max_level = max_level

        # -- hyper-parameters ----------------------------------------------
        self.alpha_eta = alpha_eta
        self.beta_eta  = beta_eta
        self.num_mcmc_samples = num_mcmc_samples

        # -- RNG ------------------------------------------------------------
        self.seed = seed
        random.seed(self.seed)
        np.random.seed(self.seed)

        # -- noise level ----------------------------------------------------
        if global_noise_level is None:
            self.sigma = self._estimate_image_noise(self.image)
        else:
            self.sigma = global_noise_level

        # -- root partition -------------------------------------------------
        self.root = Node(0, self.n_rows,
                         0, self.n_cols,
                         0, self.n_depth)
        self.root.eta = self.compute_eta(node_depth=0)

        # -- MCMC bookkeeping ----------------------------------------------
        self.chain_partitions = []
        self.chain_logpost   = []
        self.best_partition  = None
        self.best_logpost    = -np.inf
        self.was_accepted    = []
        self.proposed_move   = []
        self.coins           = []

    ############################################################################
    # (1)  Noise estimation
    ############################################################################
    def _estimate_image_noise(self, img):
        """
        Median-absolute-deviation estimate of \sigma from first-order differences
        along rows, columns *and* depth.
        """
        diffs = []
        if img.shape[0] > 1:      # rows
            diffs.append(img[1:, :, :] - img[:-1, :, :])
        if img.shape[1] > 1:      # columns
            diffs.append(img[:, 1:, :] - img[:, :-1, :])
        if img.shape[2] > 1:      # depth / frames
            diffs.append(img[:, :, 1:] - img[:, :, :-1])

        if not diffs:
            return 1.0

        all_diffs = np.concatenate([d.ravel() for d in diffs], axis=0)
        mad = np.median(np.abs(all_diffs))
        sigma_est = max(mad * 1.4826, 1e-10)
        return sigma_est

    ############################################################################
    # (2)  MCMC driver
    ############################################################################
    def run_mcmc_and_return_map(self):
        """
        Standard grow-/prune-/change local move sampler with Gibbs updates
        of per-node η.  On completion `self.best_partition` stores the MAP tree.
        """
        current_tree = self.copy_tree(self.root)
        current_lp   = self.log_posterior(current_tree)

        for _ in range(self.num_mcmc_samples):

            #  A) Gibbs update local etas
            self._update_local_etas(current_tree)

            #  B) Local tree move
            proposed_tree = self.propose_local_change(current_tree)
            proposed_lp   = self.log_posterior(proposed_tree)

            #  C) Metropolis–Hastings
            accept_ratio = math.exp(proposed_lp - current_lp)
            if random.random() < accept_ratio:
                current_tree = proposed_tree
                current_lp   = proposed_lp
                self.was_accepted.append(True)
            else:
                self.was_accepted.append(False)

            # Bookkeeping
            self.chain_partitions.append(self.copy_tree(current_tree))
            self.chain_logpost.append(current_lp)
            if current_lp > self.best_logpost:
                self.best_logpost   = current_lp
                self.best_partition = self.copy_tree(current_tree)

        # by convention keep MAP as current root
        self.root = self.copy_tree(self.best_partition)

    def run_mcmc(self):
        """
        Run an MCMC that explores partitions by local "grow/prune/change" moves,
        and also re-samples the prune probability eta from its Beta posterior.
        """
        current_tree = self.copy_tree(self.root)

        for _ in range(self.num_mcmc_samples):

            # (A) propose local partition change
            proposed_tree, ldiff = self.propose_local_change(current_tree)

            # (B) accept/reject
            accept_ratio = np.exp(ldiff)
            to_accept = random.random() < accept_ratio
            if to_accept:
                current_tree = proposed_tree

            self.chain_partitions.append(self.copy_tree(current_tree))
            self.was_accepted.append(to_accept)

        # self.root = self.copy_tree(self.best_partition)  # MAP
        self.root = self.copy_tree(current_tree)

    ############################################################################
    # (3)  Proposal mechanics
    ############################################################################
    def propose_local_change(self, tree_root):
        """
        1. Randomly pick a move type between GROW and PRUNE (.5 and .5).
        2. Build the set of nodes that are allowed to perform the move 
           (Bayesian CART convention):
             GROW: any leaf that is not already at max depth.
             PRUNE: any internal node whose *two* children are both leaves.
        3. If the set in step 2 is empty, repeat step 2 with the other move 
           type. (In this case, the node set for other move type is 
           guaranteed to be nonempty if self.max_level is positive.)
        4. Apply the move (GROW or PRUNE) to a uniformly chosen candidate.
        5. Return the proposed tree, as well as the difference between the 
           log posteriors of the proposed tree and the current tree. 
           (This calculation is easier to do inside of this function since 
           it has access to the node being acted on.)
        """
        new_tree   = self.copy_tree(tree_root)
        all_nodes  = self.collect_all_nodes(new_tree)
        move = random.choice(["grow", "prune"])

        if move == "prune":
            prune_cands = [nd for nd in all_nodes
                        if (not nd.is_leaf)
                        and len(nd.children) == 2  # XX redundant check?
                        and all(ch.is_leaf for ch in nd.children)]
            if prune_cands:
                target = random.choice(prune_cands)
                current_lp = self.log_posterior(target)
                self._attempt_prune(target)
                self.proposed_move.append("prune")
                proposed_lp = self.log_posterior(target)

                log_MH_ratio = proposed_lp - current_lp
                is_grow_cand_proposed = [nd.is_leaf 
                                         and self.node_depth(new_tree, nd) < self.max_level
                                         for nd in self.collect_all_nodes(new_tree)]
                log_MH_ratio += np.log(len(prune_cands) / np.sum(is_grow_cand_proposed))
                return new_tree, log_MH_ratio

        grow_cands = [nd for nd in all_nodes 
                        if nd.is_leaf 
                        and self.node_depth(new_tree, nd) < self.max_level]
        if grow_cands:
            target = random.choice(grow_cands)
            current_lp = self.log_posterior(target)
            self._attempt_split(target)
            self.proposed_move.append("grow")
            proposed_lp = self.log_posterior(target)

            log_MH_ratio = proposed_lp - current_lp
            is_prune_cand_proposed = [(not nd.is_leaf)
                                      and all(ch.is_leaf for ch in nd.children)
                                      for nd in self.collect_all_nodes(new_tree)]
            log_MH_ratio += np.log(len(grow_cands) / np.sum(is_prune_cand_proposed))
            return new_tree, log_MH_ratio

        self.proposed_move.append("nothing")
        print("propose_local_change: nothing (should never reach here)")
        print(move)
        print(all_nodes)
        return new_tree, 0.

    # -------------------------------------------------------------------------
    # Split / prune / change helpers
    # -------------------------------------------------------------------------
    def _attempt_split(self, node):
        """
        Energy-based adaptive split:
            – compute absolute Haar detail energy along every axis that can be
              split (length ≥ 2) and pick the axis with probability ∝ energy  
            – within that axis choose the location with maximum |detail|
              (acceptance proportional to that max to avoid tiny moves)
        """
        h, w, d = node.height(), node.width(), node.depth()
        if h < 2 and w < 2 and d < 2:
            return

        region = self.image[
            node.row_start:node.row_end,
            node.col_start:node.col_end,
            node.depth_start:node.depth_end
        ]

        energies, dims = [], []
        if h >= 2:
            energies.append(np.sum(np.abs(self._detail_vector(region, 0))))
            dims.append(1)
        if w >= 2:
            energies.append(np.sum(np.abs(self._detail_vector(region, 1))))
            dims.append(2)
        if d >= 2:
            energies.append(np.sum(np.abs(self._detail_vector(region, 2))))
            dims.append(3)

        if not dims:
            return
        probs = np.array(energies, dtype=float)
        probs_sum = probs.sum()
        if probs_sum == 0.:
            return
        probs = probs / probs_sum
        dim   = random.choices(dims, weights=probs, k=1)[0]
        axis  = dim - 1

        detail_vec = self._detail_vector(region, axis)
        L = region.shape[axis]

        if detail_vec.size == 0:
            split_idx = L // 2
        else:
            abs_det     = np.abs(detail_vec)
            max_abs_det = abs_det.max()
            if random.random() > (1.0 - math.exp(-max_abs_det / (self.sigma + 1e-8))):
                return
            split_idx = abs_det.argmax() + 1   # left size

        # global split coordinate & children
        if dim == 1:          # rows
            gloc = node.row_start + split_idx
            if not (node.row_start < gloc < node.row_end):
                return
            c1 = Node(node.row_start, gloc,
                      node.col_start, node.col_end,
                      node.depth_start, node.depth_end)
            c2 = Node(gloc, node.row_end,
                      node.col_start, node.col_end,
                      node.depth_start, node.depth_end)
        elif dim == 2:        # cols
            gloc = node.col_start + split_idx
            if not (node.col_start < gloc < node.col_end):
                return
            c1 = Node(node.row_start, node.row_end,
                      node.col_start, gloc,
                      node.depth_start, node.depth_end)
            c2 = Node(node.row_start, node.row_end,
                      gloc, node.col_end,
                      node.depth_start, node.depth_end)
        else:                 # depth
            gloc = node.depth_start + split_idx
            if not (node.depth_start < gloc < node.depth_end):
                return
            c1 = Node(node.row_start, node.row_end,
                      node.col_start, node.col_end,
                      node.depth_start, gloc)
            c2 = Node(node.row_start, node.row_end,
                      node.col_start, node.col_end,
                      gloc, node.depth_end)

        # finalise
        node.split_dim = dim
        node.split_loc = gloc
        node.is_leaf   = False
        c1.eta = self.compute_eta(d + 1)
        c2.eta = self.compute_eta(d + 1)
        # c1.eta = np.random.beta(self.alpha_eta, self.beta_eta)
        # c2.eta = np.random.beta(self.alpha_eta, self.beta_eta)
        node.children = [c1, c2]

    def _attempt_prune(self, node):
        """Collapse an internal node back to a leaf."""
        node.is_leaf   = True
        node.split_dim = None
        node.split_loc = None
        node.children  = []

    def _attempt_change_split(self, node):
        """
        Try changing the split dimension on an internal node, then re-split.
        If re-split fails the node becomes a leaf.
        """
        if node.is_leaf:
            return
        node.split_dim = random.choice([1, 2, 3])
        node.split_loc = None
        node.children  = []
        node.is_leaf   = True
        self._attempt_split(node)

    # -------------------------------------------------------------------------
    # Unbalanced-Haar helpers
    # -------------------------------------------------------------------------
    def _detail_vector(self, region, axis):
        """
        Return the (length-1) unbalanced-Haar detail vector along `axis`
        after summing over all other axes.
        """
        L = region.shape[axis]
        if L < 2:
            return np.array([], dtype=float)

        other_axes = tuple(i for i in range(region.ndim) if i != axis)
        profile    = region.sum(axis=other_axes)          # shape = (L,)

        csum = np.cumsum(profile)
        total = csum[-1]

        k_left  = np.arange(1, L)
        k_right = L - k_left
        s_left  = csum[:-1]
        s_right = total - s_left

        detail = np.sqrt(k_right / k_left) * s_left - \
                 np.sqrt(k_left  / k_right) * s_right

        other_size = int(np.prod([region.shape[i] for i in other_axes]))
        denom = math.sqrt(L * other_size) if other_size else 1.0
        return detail / denom if denom > 1e-12 else detail

    def map_w(self, node):
        """
        Look up the unbalanced-Haar coefficient exactly at `node.split_loc`.
        Returns 0 for leaves.
        """
        if node.is_leaf or node.split_dim is None:
            return 0.0

        region = self.image[
            node.row_start:node.row_end,
            node.col_start:node.col_end,
            node.depth_start:node.depth_end
        ]
        axis  = node.split_dim - 1
        dvec  = self._detail_vector(region, axis)
        if dvec.size == 0:
            return 0.0

        local_split = (node.split_loc - node.row_start) if axis == 0 else \
                      (node.split_loc - node.col_start) if axis == 1 else \
                      (node.split_loc - node.depth_start)
        idx = max(0, min(dvec.size - 1, local_split - 1))
        return dvec[idx]

    ############################################################################
    # (4)  Probability model
    ############################################################################
    def compute_eta(self, node_depth):
        return 0.99 * (0.499 ** node_depth)  # probability of splitting
    
    def log_posterior(self, root):
        return self.log_prior_of_partition(root) + \
               self.log_likelihood_of_partition(root)

    def log_prior_of_partition(self, root):
        lp = 0.0
        for nd in self.collect_all_nodes(root):
            nd_depth = self.node_depth(root, nd)
            nd.eta = self.compute_eta(nd_depth)  # probability of splitting
            lp += math.log(nd.eta if nd.is_leaf else (1.0 - nd.eta) + 1e-30)
        return lp

    def log_likelihood_of_partition(self, root):
        return self._recursive_loglik(root)

    def _recursive_loglik(self, node):
        if node.is_leaf:
            region = self.image[
                node.row_start:node.row_end,
                node.col_start:node.col_end,
                node.depth_start:node.depth_end
            ]
            mu  = region.mean()
            sse = np.sum((region - mu) ** 2)
            return -0.5 * sse / (self.sigma ** 2)
        else:
            w      = self.map_w(node)
            ll_here = norm.logpdf(w, 0.0, self.sigma)
            return ll_here + sum(self._recursive_loglik(ch) for ch in node.children)

    ############################################################################
    # (5)  Reconstruction
    ############################################################################
    def reconstruct_image(self, use_map=True):
        """
        Wavelet-style reconstruction from:
            – MAP tree  (use_map = True)  
            – current root (False)
        """
        tree_root = self.best_partition if (use_map and self.best_partition is not None) \
                    else self.root

        recon = np.full_like(self.image, self.image.mean(), dtype=float)

        queue = deque([tree_root])
        while queue:
            nd = queue.popleft()
            if nd.is_leaf or len(nd.children) != 2:
                continue

            w_d = self.map_w(nd)
            if abs(w_d) < 1e-15:
                queue.extend(nd.children)
                continue

            left, right = nd.children
            aN = nd.area()
            a1 = left.area()
            a2 = right.area()
            if a1 < 1 or a2 < 1:
                queue.extend(nd.children)
                continue

            w_L = w_d / math.sqrt(aN * a1 / a2)
            w_R = w_d / math.sqrt(aN * a2 / a1)

            if nd.split_dim == 1:          # rows
                sp = nd.split_loc
                recon[nd.row_start:sp,
                      nd.col_start:nd.col_end,
                      nd.depth_start:nd.depth_end] += w_L
                recon[sp:nd.row_end,
                      nd.col_start:nd.col_end,
                      nd.depth_start:nd.depth_end] -= w_R
            elif nd.split_dim == 2:        # cols
                sp = nd.split_loc
                recon[nd.row_start:nd.row_end,
                      nd.col_start:sp,
                      nd.depth_start:nd.depth_end] += w_L
                recon[nd.row_start:nd.row_end,
                      sp:nd.col_end,
                      nd.depth_start:nd.depth_end] -= w_R
            else:                          # depth
                sp = nd.split_loc
                recon[nd.row_start:nd.row_end,
                      nd.col_start:nd.col_end,
                      nd.depth_start:sp] += w_L
                recon[nd.row_start:nd.row_end,
                      nd.col_start:nd.col_end,
                      sp:nd.depth_end] -= w_R

            queue.extend(nd.children)

        return recon

    ############################################################################
    # (6)  Convenience wrappers & visualisation
    ############################################################################
    def print_tree(self, root=None, depth=0):
        root = self.root if root is None else root
        print("  " * depth + str(root))
        for c in root.children:
            self.print_tree(c, depth + 1)

    def visualize_partitions(self, use_map=True, level_limit=None):
        """
        Overlay partitions on *frame 0* only, for quick inspection.
        """
        tree_root = self.best_partition if (use_map and self.best_partition) \
                    else self.root

        fig, ax = plt.subplots()
        ax.imshow(self.image[:, :, 0], cmap='gray',
                  vmin=self.image.min(), vmax=self.image.max())

        queue = deque([(tree_root, 0)])
        while queue:
            nd, lvl = queue.popleft()
            if level_limit is not None and lvl > level_limit:
                continue
            rect = patches.Rectangle(
                (nd.col_start - 0.5, nd.row_start - 0.5),
                nd.width(), nd.height(),
                linewidth=1, edgecolor='red', facecolor='none'
            )
            ax.add_patch(rect)
            for ch in nd.children:
                queue.append((ch, lvl + 1))
        ax.set_title("UH Partition – first frame")
        ax.axis('off')
        plt.show()

    # def single_step_proposal(self, current_tree=None):
    #     """
    #     Utility: perform one MH step & return (proposed_tree, proposed_lp, acc_ratio).
    #     """
    #     current_tree = self.root if current_tree is None else current_tree
    #     self._update_local_etas(current_tree)

    #     proposed_tree = self.copy_tree(current_tree)
    #     proposed_tree = self.propose_local_change(proposed_tree)

    #     old_lp      = self.log_posterior(current_tree)
    #     proposed_lp = self.log_posterior(proposed_tree)
    #     acc_ratio   = math.exp(proposed_lp - old_lp)
    #     return proposed_tree, proposed_lp, acc_ratio

    # def single_step_proposal_backfitting(self, residual_image=None):
    #     """
    #     One MH step suitable for BART-style back-fitting loops.
    #     """
    #     if residual_image is not None:
    #         self.image = residual_image

    #     current_tree = self.root
    #     current_lp   = self.log_posterior(current_tree)

    #     self._update_local_etas(current_tree)
    #     proposed_tree = self.propose_local_change(current_tree)
    #     proposed_lp   = self.log_posterior(proposed_tree)

    #     acc_ratio = math.exp(proposed_lp - current_lp)
    #     accepted  = random.random() < acc_ratio
    #     if accepted:
    #         self.root = proposed_tree
    #         current_lp = proposed_lp
    #     self.was_accepted.append(accepted)
    #     return accepted, current_lp, acc_ratio
    
    def single_step_proposal_backfitting(self, residual_image=None):
        """
        Perform ONE Metropolis-Hastings step that is suitable for a BART-style
        back-fitting loop.

        Returns
        -------
        accepted : bool
            True if the proposal was accepted.
        acc_ratio : float
            MH acceptance ratio that was compared against U(0,1).
        """
        # 0) Optionally update the data this tree is seeing
        if residual_image is not None:
            self.image = residual_image

        current_tree = self.root                    # alias for readability

        # 1) One local grow/prune/change proposal
        proposed_tree, log_acc_ratio = self.propose_local_change(current_tree)

        # 2) MH accept / reject
        accepted = np.log(random.random() + 1e-16) < log_acc_ratio
        if accepted:
            self.root = proposed_tree
        self.was_accepted.append(accepted)
        # print(accepted)

        return accepted, log_acc_ratio

    def compute_current_likelihood(self, tree=None):
        return self.log_likelihood_of_partition(self.root if tree is None else tree)

    def visualize_map_partition_by_level(self):
        if self.best_partition is None:
            print("No MAP partition available.  Run run_mcmc() first.")
            return
        for level in range(self.max_level + 1):
            fig, ax = plt.subplots()
            ax.imshow(self.image[:, :, 0], cmap='gray',
                      vmin=self.image.min(), vmax=self.image.max())
            queue = deque([(self.best_partition, 0)])
            while queue:
                nd, lvl = queue.popleft()
                if lvl > level:
                    continue
                rect = patches.Rectangle(
                    (nd.col_start - 0.5, nd.row_start - 0.5),
                    nd.width(), nd.height(),
                    linewidth=1, edgecolor='red', facecolor='none'
                )
                ax.add_patch(rect)
                for ch in nd.children:
                    queue.append((ch, lvl + 1))
            ax.set_title(f"MAP partition up to level {level}")
            ax.axis('off')
            plt.show()

    ############################################################################
    # (7)  Utility functions (unchanged except for depth coordinates)
    ############################################################################
    def collect_all_nodes(self, root):
        stack, out = [root], []
        while stack:
            nd = stack.pop()
            out.append(nd)
            stack.extend(nd.children)
        return out

    def copy_tree(self, root):
        """
        Deep copy while preserving parent–child structure.
        """
        node_map = {}

        def clone(nd):
            new_nd = Node(nd.row_start, nd.row_end,
                          nd.col_start, nd.col_end,
                          nd.depth_start, nd.depth_end)
            new_nd.split_dim = nd.split_dim
            new_nd.split_loc = nd.split_loc
            new_nd.is_leaf   = nd.is_leaf
            new_nd.eta       = nd.eta
            node_map[nd] = new_nd
            new_nd.children = [clone(ch) for ch in nd.children]
            return new_nd

        return clone(root)

    def node_depth(self, root, target):
        queue = deque([(root, 0)])
        while queue:
            nd, depth = queue.popleft()
            if nd is target:
                return depth
            for ch in nd.children:
                queue.append((ch, depth + 1))
        return None

