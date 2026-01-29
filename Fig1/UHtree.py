import numpy as np
import math
import random
from scipy.stats import beta 
from scipy.stats import median_abs_deviation
from scipy.stats import bernoulli
from scipy.stats import norm

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import deque

################################################################################
# Node structure
################################################################################

class Node:
    """
    Represents a node (subregion) in the unbalanced Haar partition tree:
      row range: [row_start, row_end)
      col range: [col_start, col_end)
    
    Attributes:
        is_leaf:    True if this node is not split further
        split_dim:  Which dimension is used to split? (1 = vertical, 2 = horizontal)
        split_loc:  The 'global' coordinate for the boundary
        children:   List of child nodes (2 children if internal, else [])
    """
    __slots__ = (
        "row_start","row_end","col_start","col_end",
        "split_dim","split_loc","depth","children","is_leaf","eta"
    )

    def __init__(self, row_start, row_end, col_start, col_end):
        self.row_start = row_start
        self.row_end   = row_end
        self.col_start = col_start
        self.col_end   = col_end
        self.split_dim = None
        self.split_loc = None
        self.is_leaf   = True
        self.depth     = None
        self.children  = []
        self.eta       = None  # node-specific prune probability

    def height(self):
        return self.row_end - self.row_start

    def width(self):
        return self.col_end - self.col_start

    def area(self):
        return self.height() * self.width()

    def __repr__(self):
        return (f"Node(r=[{self.row_start},{self.row_end}), "
                f"c=[{self.col_start},{self.col_end}), "
                f"leaf={self.is_leaf}, "
                f"depth={self.depth}, "
                f"eta={self.eta:.3f}, "
                f"dim={self.split_dim}, loc={self.split_loc})")


################################################################################
# Bayesian Unbalanced Haar Partitioning Class
################################################################################

class BayesImagePartitionerUH_localeta:
    """
    A fully Bayesian unbalanced Haar (UH) partitioning approach for a single image.
    - Uses an MCMC to sample from the posterior over partitions + prune probability eta.
    - Allows wavelet-based reconstruction from a chosen partition sample 
      (e.g., MAP or last sample or posterior average).
    """

    def __init__(
        self,
        image,
        max_level=None,
        alpha_eta=1.0,
        beta_eta=1.0,
        global_noise_level=None,
        num_mcmc_samples=500,
        seed=42
    ):
        """
        Args:
            image (np.ndarray): A 2D grayscale image array.
            max_level (int): Maximum depth of splitting. If None, a heuristic is used.
            alpha_eta, beta_eta: Beta prior hyperparameters for the global prune probability 'eta'.
            global_noise_level (float or None): 
                - If None, code estimates a global sigma from the image via median absolute deviation.
                - Otherwise, specify a fixed noise level.
            num_mcmc_samples (int): Number of MCMC iterations.
            seed (int): Random seed for reproducibility.
        """
        if image.ndim == 3:
            # Convert color to grayscale
            image = image.mean(axis=2)
        self.image = image
        self.n_rows, self.n_cols = image.shape
        self.n = self.n_rows * self.n_cols

        # If user doesn't specify max_level, pick a heuristic
        if max_level is None:
            # Example: sum of log2 of each dimension
            self.max_level = int(math.log2(self.n_rows) + math.log2(self.n_cols))
        else:
            self.max_level = max_level

        self.alpha_eta = alpha_eta
        self.beta_eta  = beta_eta
        self.num_mcmc_samples = num_mcmc_samples
        self.seed = seed
        random.seed(self.seed)
        np.random.seed(self.seed)

        # If user doesn't specify sigma, do a global estimate
        if global_noise_level is None:
            self.sigma = self._estimate_image_noise(image)
        else:
            self.sigma = global_noise_level

        # Start with a single-node (root) partition
        self.root = Node(0, self.n_rows, 0, self.n_cols)
        # self.root.eta = np.random.beta(self.alpha_eta, self.beta_eta)            
        self.root.eta = self.compute_eta(node_depth=0)       
        self.root.depth = 0


        # store MCMC
        self.chain_partitions = []
        # self.chain_logpost = []
        self.best_partition = None
        # self.best_logpost = -np.inf
        self.was_accepted = []
        self.proposed_move = []
        self.coins = []

    ############################################################################
    # Step 1: Noise estimation (if not user-provided)
    ############################################################################
    def _estimate_image_noise(self, img):
        """
        Estimate global noise from image differences (median absolute deviation).
        """
        diffs = []
        # Horizontal diffs
        if img.shape[1] > 1:
            diffs.append(img[:, 1:] - img[:, :-1])
        # Vertical diffs
        if img.shape[0] > 1:
            diffs.append(img[1:, :] - img[:-1, :])

        if not diffs:
            # If image is 1x1 or similarly degenerate
            return 1.0

        all_diffs = np.concatenate([d.flatten() for d in diffs], axis=0)
        mad = np.median(np.abs(all_diffs))
        sigma_est = mad * 1.4826
        if sigma_est <= 1e-10:
            sigma_est = 1e-10
        return sigma_est

    ############################################################################
    # Step 2: MCMC driver
    ############################################################################
    # def run_mcmc_and_return_map(self):
    #     """
    #     Run an MCMC that explores partitions by local "grow/prune/change" moves,
    #     and also re-samples the prune probability eta from its Beta posterior.
    #     """
    #     current_tree = self.copy_tree(self.root)
    #     current_lp   = self.log_posterior(current_tree)

    #     for _ in range(self.num_mcmc_samples):
    #         # (A) update each node's local eta
    #         self._update_local_etas(current_tree)  # assigns new eta values based on Beta distr, which depends on node only if it is leaf or interior

    #         # (B) propose local partition change
    #         proposed_tree = self.propose_local_change(current_tree)
    #         proposed_lp   = self.log_posterior(proposed_tree)

    #         # (C) accept/reject
    #         accept_ratio = np.exp(proposed_lp - current_lp)
    #         to_accept = random.random() < accept_ratio
    #         if to_accept:
    #             current_tree = proposed_tree
    #             current_lp   = proposed_lp

    #         # self.was_accepted[iteration] = to_accept
    #         self.chain_partitions.append(self.copy_tree(current_tree))
    #         self.chain_logpost.append(current_lp)

    #         if current_lp > self.best_logpost:
    #             self.best_logpost = current_lp
    #             self.best_partition = self.copy_tree(current_tree)

    #     self.root = self.copy_tree(self.best_partition)  # MAP
    
    def run_mcmc(self):
        """
        Run an MCMC that explores partitions by local "grow/prune/change" moves,
        and also re-samples the prune probability eta from its Beta posterior.
        """
        current_tree = self.copy_tree(self.root)

        for _ in range(self.num_mcmc_samples):

            # (A) propose local partition change
            proposed_tree, ldiff = self.propose_local_change_v2(current_tree)

            # (B) accept/reject
            accept_ratio = np.exp(ldiff)
            to_accept = random.random() < accept_ratio
            if to_accept:
                current_tree = proposed_tree

            self.chain_partitions.append(self.copy_tree(current_tree))
            self.was_accepted.append(to_accept)

        # self.root = self.copy_tree(self.best_partition)  # MAP
        self.root = self.copy_tree(current_tree)

    ###########################################################################
    # local coin-flip approach
    ###########################################################################
    def _valid_splits_for_node(self, node):
        """Return list of (dim, gloc) valid splits for 'node' in global coords."""
        h, w = node.height(), node.width()
        out = []
        if h >= 2:
            for gloc in range(node.row_start + 1, node.row_end):
                out.append((1, gloc))
        if w >= 2:
            for gloc in range(node.col_start + 1, node.col_end):
                out.append((2, gloc))
        return out

    def _apply_forced_split(self, node, dim, gloc):
        """Deterministically set node's split to (dim, gloc) and create 2 children."""
        if dim == 1:
            assert node.row_start < gloc < node.row_end
            c1 = Node(node.row_start, gloc, node.col_start, node.col_end)
            c2 = Node(gloc, node.row_end, node.col_start, node.col_end)
        else:
            assert node.col_start < gloc < node.col_end
            c1 = Node(node.row_start, node.row_end, node.col_start, gloc)
            c2 = Node(node.row_start, node.row_end, gloc, node.col_end)
        node.split_dim = dim
        node.split_loc = gloc
        node.is_leaf   = False
        # depth & eta
        node.depth = self.node_depth(self.root, node) if node.depth is None else node.depth
        c1.depth = node.depth + 1
        c2.depth = node.depth + 1
        c1.eta   = self.compute_eta(c1.depth)
        c2.eta   = self.compute_eta(c2.depth)
        node.children = [c1, c2]

    def _forced_energy_split(self, node):
        """Like _attempt_split, but guarantees a split if feasible (uses max-|detail| or midpoint)."""
        h, w = node.height(), node.width()
        if h < 2 and w < 2:
            return False
        region = self.image[node.row_start:node.row_end, node.col_start:node.col_end]
        # pick dimension
        d1 = self._detail_vector(region, axis=0) if h >= 2 else np.array([])
        d2 = self._detail_vector(region, axis=1) if w >= 2 else np.array([])
        if d1.size == 0 and d2.size == 0:
            return False
        if d1.size and d2.size:
            e1 = np.sum(np.abs(d1)); e2 = np.sum(np.abs(d2))
            dim = 1 if (e1 >= e2) else 2
        elif d1.size:
            dim = 1
        else:
            dim = 2
        # pick location
        if dim == 1:
            idx = np.argmax(np.abs(d1)) + 1 if d1.size else (h // 2)
            gloc = node.row_start + idx
        else:
            idx = np.argmax(np.abs(d2)) + 1 if d2.size else (w // 2)
            gloc = node.col_start + idx
        # apply
        self._apply_forced_split(node, dim, gloc)
        return True
    
    def propose_local_change_v2(self, tree_root):
        """
        Four Bayes-CART-style local moves with user-set probabilities.
        Moves: grow, prune, change, swap (restricted: same-dimension parent/child).
        Returns: (new_tree, log_MH_ratio).
        """
        if op_probs is None:
            op_probs = {"grow":0.4, "prune":0.4, "change":0.15, "swap":0.05}
        # copy working tree
        new_tree  = self.copy_tree(tree_root)
        all_nodes = self.collect_all_nodes(new_tree)

        # candidate sets
        grow_cands  = [nd for nd in all_nodes if nd.is_leaf and self.node_depth(new_tree, nd) < self.max_level]
        prune_cands = [nd for nd in all_nodes if (not nd.is_leaf) and all(ch.is_leaf for ch in nd.children)]
        # change: internal nodes with at least one alternative split (dim,loc) != current
        change_cands = []
        for nd in all_nodes:
            if nd.is_leaf:
                continue
            choices = self._valid_splits_for_node(nd)
            choices = [(d,g) for (d,g) in choices if not (nd.split_dim == d and nd.split_loc == g)]
            if choices:
                change_cands.append((nd, choices))
        # swap: parent with an internal child where both split in the same dimension
        swap_pairs = []
        for nd in all_nodes:
            if nd.is_leaf: 
                continue
            for ci, ch in enumerate(nd.children):
                if (not ch.is_leaf) and (nd.split_dim == ch.split_dim):
                    swap_pairs.append((nd, ci))

        cand_map = {
            "grow":   grow_cands,
            "prune":  prune_cands,
            "change": change_cands,
            "swap":   swap_pairs
        }

        # pick move by probabilities, renormalizing over non-empty sets
        moves, weights = zip(*[(m, op_probs[m]) for m in ("grow","prune","change","swap") if cand_map[m]])
        if not moves:
            # nothing to do
            return new_tree, 0.0
        probs = np.array(weights, dtype=float); probs /= probs.sum()
        move = random.choices(moves, weights=probs, k=1)[0]

        # --------------------------
        # PRUNE
        # --------------------------
        if move == "prune":
            target = random.choice(prune_cands)
            target.depth = self.node_depth(new_tree, target)
            current_lp = self.log_posterior_v2(target)
            self._attempt_prune(target)  # make leaf
            proposed_lp = self.log_posterior_v2(target)

            # proposal correction: node-choice set sizes
            prune_num = len(prune_cands)
            # recompute #grow cands in proposed tree
            grow_cands_prop = [nd for nd in self.collect_all_nodes(new_tree)
                               if nd.is_leaf and self.node_depth(new_tree, nd) < self.max_level]
            log_q_ratio = np.log(prune_num / max(1, len(grow_cands_prop)))
            return new_tree, (proposed_lp - current_lp) + log_q_ratio

        # --------------------------
        # GROW
        # --------------------------
        if move == "grow":
            target = random.choice(grow_cands)
            target.depth = self.node_depth(new_tree, target)
            current_lp = self.log_posterior_v2(target)
            ok = self._forced_energy_split(target)
            if not ok:
                return new_tree, 0.0  # degenerate; very rare
            proposed_lp = self.log_posterior_v2(target)

            grow_num = len(grow_cands)
            prune_cands_prop = [nd for nd in self.collect_all_nodes(new_tree)
                                if (not nd.is_leaf) and all(ch.is_leaf for ch in nd.children)]
            log_q_ratio = np.log(grow_num / max(1, len(prune_cands_prop)))
            return new_tree, (proposed_lp - current_lp) + log_q_ratio

        # --------------------------
        # CHANGE (uniform over alternative (dim,loc))
        # --------------------------
        if move == "change":
            target, choices = random.choice(change_cands)
            target.depth = self.node_depth(new_tree, target)
            current_lp = self.log_posterior_v2(target)

            # choose alternative uniformly and rebuild just below 'target'
            new_dim, new_gloc = random.choice(choices)
            self._attempt_prune(target)  # drop its current children
            self._apply_forced_split(target, new_dim, new_gloc)

            proposed_lp = self.log_posterior_v2(target)
            # reverse will see K_new alternatives
            choices_prop = self._valid_splits_for_node(target)
            choices_prop = [(d,g) for (d,g) in choices_prop if not (target.split_dim == d and target.split_loc == g)]
            K_old = len(choices)
            K_new = max(1, len(choices_prop))
            log_q_ratio = np.log(K_old / K_new)
            return new_tree, (proposed_lp - current_lp) + log_q_ratio

        # --------------------------
        # SWAP (same-dimension parent/child, swap split locations)
        # --------------------------
        if move == "swap":
            parent, child_idx = random.choice(swap_pairs)
            child = parent.children[child_idx]
            d = parent.split_dim  # same for both
            parent.depth = self.node_depth(new_tree, parent)
            child.depth  = parent.depth + 1
            current_lp = self.log_posterior_v2(parent)

            # record old locations
            l_parent_old = parent.split_loc
            l_child_old  = child.split_loc

            # (1) rebuild parent at child's location
            self._attempt_prune(parent)
            self._apply_forced_split(parent, d, l_child_old)

            # (2) identify the same side 'child_idx' under new parent and rebuild it at l_parent_old
            new_child = parent.children[child_idx]
            # ensure l_parent_old lies strictly inside that child's span (otherwise invalid)
            if d == 1:
                ok = (new_child.row_start < l_parent_old < new_child.row_end)
            else:
                ok = (new_child.col_start < l_parent_old < new_child.col_end)
            if not ok:
                # invalid swap for this pair; revert to no-op (could also resample another pair)
                return new_tree, 0.0
            self._attempt_prune(new_child)
            self._apply_forced_split(new_child, d, l_parent_old)

            proposed_lp = self.log_posterior_v2(parent)
            # proposal correction: pair counts
            pairs_old = len(swap_pairs)
            pairs_new = len([ (nd,ci) for nd in self.collect_all_nodes(new_tree)
                              if (not nd.is_leaf)
                              for ci,ch in enumerate(nd.children)
                              if (not ch.is_leaf) and (nd.split_dim == ch.split_dim) ])
            log_q_ratio = np.log(pairs_old / max(1, pairs_new))
            return new_tree, (proposed_lp - current_lp) + log_q_ratio

    def _attempt_split(self, node):
        h, w = node.height(), node.width()
        if h < 2 and w < 2:
            return

        # Get the region and compute detail vectors for both axes
        region = self.image[node.row_start:node.row_end, node.col_start:node.col_end]
        d1_vec = self._detail_vector(region, axis=0) if h >= 2 else np.array([])
        d2_vec = self._detail_vector(region, axis=1) if w >= 2 else np.array([])

        energy_d1 = np.sum(np.abs(d1_vec)) if d1_vec.size > 0 else 0.0
        energy_d2 = np.sum(np.abs(d2_vec)) if d2_vec.size > 0 else 0.0
        eps = 1e-10
        p_d1 = energy_d1 / (energy_d1 + energy_d2 + eps)

        if h >= 2 and w >= 2:
            dim = 1 if random.random() < p_d1 else 2
        elif h >= 2:
            dim = 1
        elif w >= 2:
            dim = 2
        else:
            return

        axis = dim - 1
        detail_vec = self._detail_vector(region, axis)
        length = region.shape[axis]

        if detail_vec.size == 0:
            if length < 2:
                return
            split_idx = length // 2
        else:
            abs_detail = np.abs(detail_vec)
            max_diff = np.max(abs_detail)
            prob_accept = 1 - np.exp(-max_diff / (self.sigma + 1e-8))
            if random.random() > prob_accept:
                return
            split_idx = np.argmax(abs_detail) + 1

        if dim == 1:
            gloc = node.row_start + split_idx
            if not (node.row_start < gloc < node.row_end):
                return
            node.split_dim = 1
            node.split_loc = gloc
            node.is_leaf = False
            c1 = Node(node.row_start, gloc, node.col_start, node.col_end)
            c2 = Node(gloc, node.row_end, node.col_start, node.col_end)
        else:
            gloc = node.col_start + split_idx
            if not (node.col_start < gloc < node.col_end):
                return
            node.split_dim = 2
            node.split_loc = gloc
            node.is_leaf = False
            c1 = Node(node.row_start, node.row_end, node.col_start, gloc)
            c2 = Node(node.row_start, node.row_end, gloc, node.col_end)
        
        c1.depth = node.depth + 1
        c2.depth = c1.depth

        c1.eta = self.compute_eta(c1.depth)
        c2.eta = self.compute_eta(c2.depth)
        node.children = [c1, c2]


    def _attempt_prune(self, node):
        """
        Prune an internal node, discarding children and making it a leaf.
        """
        node.is_leaf   = True
        node.split_dim = None
        node.split_loc = None
        node.children  = []

    def _attempt_change_split(self, node):
        """
        If node is internal, try to switch dimension or move the boundary.
        This might fail to produce a valid boundary, effectively pruning the node if so.
        """
        if node.is_leaf:
            return
        old_dim = node.split_dim
        old_loc = node.split_loc

        new_dim=random.choice([1,2])
        node.split_dim=new_dim
        node.split_loc=None
        node.children=[]
        node.is_leaf=True
        self._attempt_split(node)

    def _detail_vector(self, region, axis):
        length=region.shape[axis]
        if length<2:
            return np.array([],dtype=float)
        axis_other=1 if axis==0 else 0
        profile=region.sum(axis=axis_other)
        cumsum=np.cumsum(profile)
        total=cumsum[-1]
        count_left=np.arange(1,length)
        sum_left=cumsum[:-1]
        count_right=length-count_left
        sum_right=total-sum_left
        detail=np.sqrt(count_right/count_left)*sum_left - np.sqrt(count_left/count_right)*sum_right
        denom=math.sqrt(length*region.shape[axis_other])
        if denom<1e-12:
            return detail
        return detail/denom

    ###########################################################################
    # Probability model
    ###########################################################################
    def compute_eta(self, node_depth):
        return 0.99 * (0.499 ** node_depth)  # probability of splitting
    
    def log_posterior_v2(self, root):
        return self.log_prior_of_partition_v2(root) + self.log_likelihood_of_partition(root)

    def log_prior_of_partition_v2(self, root): # self.node_depth(new_tree, nd)
        val = 0.0
        all_nodes = self.collect_all_nodes(root)
        for nd in all_nodes:
            nd.eta = self.compute_eta(self.node_depth(root, nd))  # probability of splitting
            if nd.is_leaf:
                val += math.log((1.0 - nd.eta) + 1e-30)
            else:
                val += math.log(nd.eta + 1e-30)
        return val

    def log_likelihood_of_partition(self, root):
        """
        A wavelet-based likelihood: 
         - Each internal node contributes a wavelet coefficient detail ~ Normal(0, sigma^2).
         - Leaf nodes are approximated by a single patch with SSE penalized.

        This is a simplified demonstration:
         - For each internal node, compute wavelet detail 'w_d'
           => Add norm.logpdf(w_d, 0, sigma) to the log-likelihood
         - For each leaf node, compute SSE within that region 
           => - SSE/(2*sigma^2). (Omitting some constants.)
        """
        return self._recursive_loglik(root)

    def _recursive_loglik(self, node):
        if node.is_leaf:
            region=self.image[node.row_start:node.row_end,node.col_start:node.col_end]
            m=np.mean(region)
            sse=np.sum((region-m)**2)
            return -0.5*sse/(self.sigma**2)
        else:
            w=self.map_w(node)
            ll_node=norm.logpdf(w, 0.0, self.sigma)
            ll_ch=0.0
            for c in node.children:
                ll_ch+=self._recursive_loglik(c)
            return ll_node+ll_ch

    def map_w(self, node):
        """
        Unbalanced Haar 'detail coefficient' for node's chosen dimension & location.
        If leaf, return 0.
        If internal, compute wavelet detail at the chosen boundary.
        """
        if node.is_leaf or node.split_dim is None:
            return 0.0
        d=node.split_dim
        region=self.image[node.row_start:node.row_end,node.col_start:node.col_end]
        axis=d-1
        detail_vec=self._detail_vector(region,axis=axis)
        if detail_vec.size==0:
            return 0.0
        local_split=(node.split_loc-node.row_start) if d==1 else (node.split_loc-node.col_start)
        idx=local_split-1
        idx=max(0, min(detail_vec.size-1, idx))
        return detail_vec[idx]

    ###########################################################################
    # Reconstruction
    ###########################################################################
    def reconstruct_image(self, use_map=True):
        """
        Reconstruct the image from the partition tree. 
        The original code's approach was to:
         1) start from a baseline (e.g. global mean)
         2) for each node in BFS order, apply wavelet detail to left child, negative detail to right child
        Here we replicate that logic for the tree we choose (MAP or last sample).
        
        Args:
            use_map (bool): If True, reconstruct from the MAP partition 
                            (self.best_partition). Otherwise, from self.root 
                            (which might be last sample).
        Returns:
            np.ndarray of same shape as self.image, with the wavelet reconstruction.
        """
        if use_map and (self.best_partition is not None):
            tree_root=self.best_partition
        else:
            tree_root=self.root
        recon=np.zeros_like(self.image,dtype=float)
        global_mean=np.mean(self.image)
        recon[:]=global_mean

        queue=deque([tree_root])
        while queue:
            nd=queue.popleft()
            if nd.is_leaf:
                continue
            w_d=self.map_w(nd)
            if abs(w_d)<1e-15:
                for ch in nd.children:
                    queue.append(ch)
                continue
            if len(nd.children)!=2:
                continue
            c1,c2=nd.children
            aN=nd.area()
            a1=c1.area()
            a2=c2.area()
            if a1<1 or a2<1 or aN<1:
                for ch in nd.children:
                    queue.append(ch)
                continue
            w_left = w_d/np.sqrt(aN*a1/a2)
            w_right= w_d/np.sqrt(aN*a2/a1)

            if nd.split_dim==1:
                sp=nd.split_loc
                recon[nd.row_start:sp, nd.col_start:nd.col_end]+=w_left
                recon[sp:nd.row_end, nd.col_start:nd.col_end]-=w_right
            else:
                sp=nd.split_loc
                recon[nd.row_start:nd.row_end, nd.col_start:sp]+=w_left
                recon[nd.row_start:nd.row_end, sp:nd.col_end]-=w_right

            queue.append(c1)
            queue.append(c2)
        return recon

    ###########################################################################
    # Visualization and printing
    ###########################################################################
    def print_tree(self, root=None, depth=0):
        if root is None:
            root=self.root
        indent="  "*depth
        print(f"{indent}{root}")
        for c in root.children:
            self.print_tree(c, depth+1)

    def visualize_partitions(self, use_map=True, level_limit=None):
        if use_map and self.best_partition is not None:
            tree_root=self.best_partition
        else:
            tree_root=self.root
        fig,ax=plt.subplots()
        ax.imshow(self.image,cmap='gray',vmin=self.image.min(),vmax=self.image.max())
        queue=deque([(tree_root,0)])
        while queue:
            nd, lvl=queue.popleft()
            if level_limit is not None and lvl>level_limit:
                continue
            rect=patches.Rectangle(
                (nd.col_start-0.5, nd.row_start-0.5),
                nd.width(), nd.height(),
                linewidth=1, edgecolor='red', facecolor='none'
            )
            ax.add_patch(rect)
            for ch in nd.children:
                queue.append((ch,lvl+1))
        ax.set_title("UH Partition Visualization")
        ax.axis('off')
        plt.show()

    # --------------------------------------------------------------------
    # Back-fitting–oriented one–step MH move
    # --------------------------------------------------------------------
    def single_step_proposal_backfitting(self, residual_image: np.ndarray | None = None):
        """
        Perform ONE Metropolis-Hastings step that is suitable for a BART-style
        back-fitting loop.

        Parameters
        ----------
        residual_image : np.ndarray or None
            If not None, *replaces* self.image for this step – use this to pass
            the partial residual ( y – Σ_{ℓ≠t} g_ℓ(x) ).  If None, the method
            uses the image already stored in the object.

        Returns
        -------
        accepted : bool
            True if the proposal was accepted.
        new_logpost : float
            Log-posterior of the (possibly accepted) current tree after the step.
        acc_ratio : float
            MH acceptance ratio that was compared against U(0,1).
        """
        # 0) Optionally update the data this tree is seeing
        if residual_image is not None:
            self.image = residual_image

        current_tree = self.root                    # alias for readability

        # 1) One local grow/prune/change proposal
        proposed_tree, log_acc_ratio = self.propose_local_change_v2(current_tree)

        # 2) MH accept / reject
        # print('log_acc_ratio', log_acc_ratio)
        # acc_ratio = math.exp(ldiff)
        accepted = np.log(random.random() + 1e-16) < log_acc_ratio
        if accepted:
            self.root = proposed_tree
        self.was_accepted.append(accepted)
        # print(accepted)

        return accepted, log_acc_ratio

    def compute_current_likelihood(self, tree=None):
        """
        Return the (log) data-likelihood of 'tree' under the current sigma,
        ignoring the node-wise eta prior terms.
        """
        if tree is None:
                tree = self.root
        return self.log_likelihood_of_partition(tree)
    def visualize_map_partition_by_level(self):
        if self.best_partition is None:
            print("No MAP partition found yet. Run run_mcmc() first.")
            return
        for level in range(self.max_level+1):
            fig,ax=plt.subplots()
            ax.imshow(self.image,cmap='gray',
                      vmin=self.image.min(),vmax=self.image.max())
            queue=deque([(self.best_partition,0)])
            while queue:
                nd,lvl=queue.popleft()
                if lvl>level:
                    continue
                rect=patches.Rectangle(
                    (nd.col_start-0.5, nd.row_start-0.5),
                    nd.width(), nd.height(),
                    linewidth=1, edgecolor='red', facecolor='none'
                )
                ax.add_patch(rect)
                for ch in nd.children:
                    queue.append((ch,lvl+1))
            ax.set_title(f"MAP Partition up to Level {level}")
            ax.axis('off')
            plt.show()

    def collect_all_nodes(self, root):
        stack=[root]
        result=[]
        while stack:
            nd=stack.pop()
            result.append(nd)
            stack.extend(nd.children)
        return result

    def copy_tree(self, root):
        node_map={}
        def clone(nd):
            new_nd=Node(nd.row_start, nd.row_end, nd.col_start, nd.col_end)
            new_nd.split_dim=nd.split_dim
            new_nd.split_loc=nd.split_loc
            new_nd.is_leaf=nd.is_leaf
            new_nd.eta=nd.eta
            new_nd.children=[]
            node_map[nd]=new_nd
            for ch in nd.children:
                new_ch=clone(ch)
                new_nd.children.append(new_ch)
            return new_nd
        return clone(root)

    def node_depth(self,root,target):
        q=deque([(root,0)])
        while q:
            nd,d=q.popleft()
            if nd==target:
                return d
            for c in nd.children:
                q.append((c,d+1))
        return None
        

class ImagePartitionerUH:

    def __init__(self, image, max_level=None, divisible_dim=[1,2], seed=None, cut_at_midpoint=False, can_prune_before_max_level = True, 
                 prior_slab_prob_func=None, transition_kernel_func=None, learned_params=None, noise_level=-1):
        """
        noise_level: if >=0, use this noise level as sigma for all nodes (no MAD).
                     if <0, use MAD-based node-specific sigma estimation.
        """
        if image.ndim == 3:
            image = image.mean(axis=2)
        self.image = image
        self.seed = seed
        self.X_dim = np.ndim(image)
        self.n_rows, self.n_cols = image.shape
        self.n = self.n_rows * self.n_cols
        self.learned_params = learned_params
        self.noise_level = noise_level

        for dim in divisible_dim:
            if dim not in [1,2]:
                raise ValueError("divisible_dim must contain only 1 or 2.")
        self.divisible_dim = divisible_dim
        self.cut_at_midpoint = cut_at_midpoint
        self.can_prune_before_max_level = can_prune_before_max_level
        if max_level is None:
            self.max_level = int(math.log2(self.n_rows) + math.log2(self.n_cols)) if self.cut_at_midpoint else int(self.n_rows + self.n_cols - 2)
        else:
            self.max_level = max_level

        self.partitions = {level: [] for level in range(self.max_level + 1)}
        root_node = ((0, self.n_rows), (0, self.n_cols))
        self.partitions[0].append(root_node)
        self.tree_depth = 0        
        self.states_sas = {root_node: 1}  # each node will have a state: either 0 (spike) or 1 (slab)
        self.states_prune = {root_node: 0}  # each node will have a state: either 0 (no prune) or 1 (prune)
        self.logPhi = {}  # produces a dramatic speed increase

        # Compute sigma for root node
        self.node_sigma = {}
        self.node_sigma[root_node] = self.compute_node_sigma(root_node)
        self.estimated_sigma = np.max([self.compute_node_sigma(root_node), 0.1]) # XX to stabilize w_d(A)

        self.mean_pixel_value = np.mean(image)
        # print('Mean pixel value:', self.mean_pixel_value)
        
        if prior_slab_prob_func is not None:
            self.prior_slab_probability = prior_slab_prob_func
        if transition_kernel_func is not None:
            self.transition_kernel = transition_kernel_func

    def compute_node_sigma(self, node):
        """
        Compute the noise standard deviation at this node.

        If noise_level >= 0, return that value directly.
        Otherwise, use MAD from both horizontal and vertical differences to capture variability.
        """
        if self.noise_level >= 0:
            return self.noise_level

        (row_start, row_end), (col_start, col_end) = node
        region = self.image[row_start:row_end, col_start:col_end]

        default_val = 1. # XX should be 0.? or 0.1 for numerical stability?

        # If region too small, fallback
        if region.size < 2:
            return default_val

        # Compute both horizontal and vertical differences
        diffs_row = region[1:,:] - region[:-1,:] if region.shape[0] > 1 else np.array([])
        diffs_col = region[:,1:] - region[:,:-1] if region.shape[1] > 1 else np.array([])
        
        diffs_all = []
        if diffs_row.size > 0:
            diffs_all.append(diffs_row.flatten())
        if diffs_col.size > 0:
            diffs_all.append(diffs_col.flatten())
        
        if not diffs_all:
            # No differences because region might be 1x1
            return default_val
        
        diffs_all = np.concatenate(diffs_all)
        sigma_hat = median_abs_deviation(diffs_all, scale=1) * 1.4826
        if sigma_hat <= 0:
            sigma_hat = default_val
        return sigma_hat

    def create_data_dependent_partitions(self):
        print('start of create_data_dependent_partitions')
        if self.seed is not None:
            np.random.seed(self.seed)
        max_level_with_nodes = 0
        for level in range(1, self.max_level + 1):
            previous_level = level - 1
            print('level', level, '---------------------------------------')
            for node in self.partitions[previous_level]:
                max_level_with_nodes = previous_level
                # node_state = self.states_sas[node]
                node_prune_state = self.states_prune[node]
                # If prune or atom, no split
                if node_prune_state == 1 or self.is_atom(node):
                    continue

                # Now we have meaningful sigma at node, dimension selection will favor homogeneity
                lambda_tilde_vec = self.posterior_split_probability_no_s(node)
                # print(node, 'lambda_tilde_vec before normalization', lambda_tilde_vec)
                sum_lambda_tilde_vec = np.sum(lambda_tilde_vec)
                # print('sum_lambda_tilde_vec', sum_lambda_tilde_vec)
                if sum_lambda_tilde_vec == 0: 
                    print(f"Cannot split partition {node} at level {level}. sum(lambda_tilde_vec) is zero.")
                    if self.can_prune_before_max_level:
                        self.states_prune[node] = 1
                        continue
                    prob_split_in_dim1 = 0.5
                else:

                    if len(lambda_tilde_vec) <= 1: 
                        print("len(lambda_tilde_vec) <= 1")

                    # Probability of splitting in dimension 1
                    lambda_tilde_vec = lambda_tilde_vec / sum_lambda_tilde_vec
                    # print(node, 'lambda_tilde_vec after normalization', lambda_tilde_vec)
                    prob_split_in_dim1 = lambda_tilde_vec[0] if len(lambda_tilde_vec) > 1 else 0.5
                # prob_split_in_dim1 /= sum_lambda_tilde_vec

                # if node == ((0, self.n_rows), (0, self.n_cols)):
                # print([self.prior_split_probability(node, dd) for dd in [1,2]])
                # print(node, 'lambda_tilde_vec', lambda_tilde_vec)
                # print(node, 'prob_of_splitting_in_dim2', prob_of_splitting_in_dim2)

                try:
                    d = bernoulli.rvs(1.-prob_split_in_dim1, size=1)[0] + 1
                except ValueError:
                    print('ValueError')
                    d = 1 if prob_split_in_dim1 > 0.5 else 2

                # print('d', d)

                children = self.fit_children(node, d)
                if children is not None:
                    self.partitions[level].extend(children)
                    for child in children:
                        # Set child's prune state
                        if self.can_prune_before_max_level:
                            prob_prune = self.posterior_prune_probability(child, node_prune_state)
                            # print(child, 'posterior prob_prune', prob_prune)
                            child_state = bernoulli.rvs(prob_prune, size=1)[0]
                            self.states_prune.update({child: child_state})
                        else:
                            self.states_prune.update({child: 0})

                        # Set child's spike/slab state
                        if self.states_prune[child] == 1:
                            self.states_sas.update({child: 0})
                        else:
                            prob_slab = self.posterior_slab_probability(child, d)
                            child_state = bernoulli.rvs(prob_slab, size=1)[0]
                            self.states_sas.update({child: child_state})

                        # Compute child's noise standard deviation (internal node or leaf)
                        self.node_sigma[child] = self.compute_node_sigma(child)
                else:
                    print(f"Cannot split partition {node} at level {level}.")
                    continue
        self.tree_depth = max_level_with_nodes
        return self.partitions

    def fit_children(self, node, direction):
        (row_start, row_end), (col_start, col_end) = node
        if direction == 1:
            if row_end - row_start < 2:
                return None
            split_point = row_start + self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=0)
            child1 = ((row_start, split_point), (col_start, col_end))
            child2 = ((split_point, row_end), (col_start, col_end))
            return (child1, child2)
        elif direction == 2:
            if col_end - col_start < 2:
                return None
            split_point = col_start + self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=1)
            child1 = ((row_start, row_end), (col_start, split_point))
            child2 = ((row_start, row_end), (split_point, col_end))
            return (child1, child2)
        else:
            raise ValueError("Invalid direction. Use 1 for vertical or 2 for horizontal.")

    def get_A(self, point, j):
        x, y = point
        if not (0 <= x < self.n_rows) or not (0 <= y < self.n_cols):
            raise ValueError("Pixel coordinates out of image bounds.")
        if not (0 <= j <= self.max_level):
            raise ValueError(f"Level j must be between 0 and {self.max_level}.")

        for partition in self.partitions[j]:
            (a, b), (c, d) = partition
            if a <= x < b and c <= y < d:
                return partition
        raise ValueError("Partition containing the pixel not found at the specified level.")

    def print_tree(self):
        def recurse_print(node, depth):
            if depth > self.max_level:
                return
            indent = "    " * depth
            sigma_val = self.node_sigma.get(node, None)
            print(f"{indent}Level {depth}: {node}, sigma: {sigma_val}")
            if depth < self.max_level:
                children = self.fit_children(node, 1) or self.fit_children(node, 2)
                if children:
                    for child in children:
                        recurse_print(child, depth + 1)

        for root in self.partitions[0]:
            recurse_print(root, depth=0)

    def visualize_partitions(self, level_to_visualize):
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(self.image, cmap='gray', vmin=np.min(self.image), vmax=np.max(self.image))
        for level in range(level_to_visualize + 1):
            if not self.partitions.get(level, []):
                continue
            for node in self.partitions[level]:
                (row_start, row_end), (col_start, col_end) = node
                rect = patches.Rectangle(
                    (col_start - 0.5, row_start - 0.5),
                    col_end - col_start,
                    row_end - row_start,
                    linewidth=5, edgecolor='red', facecolor='none'
                    )
                ax.add_patch(rect)

        plt.title(f'Image with Partitions up to Level {level_to_visualize}')
        plt.axis('off')
        plt.show()

    def visualize_partitions_ax(self, ax):
        ax.imshow(self.image, cmap='gray', vmin=np.min(self.image), vmax=np.max(self.image))
        for level, partitions in self.partitions.items():
            for rect in partitions:
                x_min, x_max = rect[0]
                x_min = x_min - 0.5
                x_max = x_max - 0.5
                y_min, y_max = rect[1]
                y_min = y_min - 0.5
                y_max = y_max - 0.5
                ax.plot([y_min, y_min, y_max, y_max, y_min],
                        [x_min, x_max, x_max, x_min, x_min],
                        color='red', linewidth=1)
    
    def _log_exp_x_plus_exp_y(self, x, y):
        # Copied from helper.cpp
        if (x == -np.inf or x == np.inf) and (y > -np.inf and y < np.inf): # XX why x==np.inf returns y?
            return y
        if (y == -np.inf or y == np.inf) and (x > -np.inf and x < np.inf):
            return x
        if (y == -np.inf or y == np.inf) and (x == -np.inf or x == np.inf):
            return x
        if x-y >= 100:
            return x
        if x-y <= -100:
            return y
        if x > y:
            return y + np.log(1 + np.exp(x-y))
        return x + np.log(1 + np.exp(y-x))

    # double log_exp_x_plus_exp_y(double x, double y)
    # {
    #     double result;
    #     if( ( std::isinf( fabs(x) ) == true ) && ( std::isinf( fabs(y) ) == false )  )
    #         result = y;
    #     else if ( ( std::isinf( fabs(x) ) == false ) && ( std::isinf( fabs(y) ) == true )  )
    #         result = x;
    #     else if ( ( std::isinf( fabs(x) ) == true ) && ( std::isinf( fabs(y) ) == true )  )
    #         result = x;
    #     else if ( x - y >= 100 ) result = x;
    #     else if ( x - y <= -100 ) result = y;
    #     else {
    #         if (x > y) {
    #             result = y + log( 1 + exp(x-y) );
    #         }
    #         else result = x + log( 1 + exp(y-x) );
    #     }
    #     return result;
    # }

    def is_atom(self, node):
        return self.get_area(node) < 1.0000000001
    
    def get_area(self, node):
        (row_start, row_end), (col_start, col_end) = node
        node_height = row_end - row_start
        node_width  = col_end - col_start
        return node_height * node_width
    
    def get_level_scaled(self, node):
        # If using BH, this returns the node's level in the tree.
        # For UH, this allows priors to depend on node size rather than level in the tree.
        return np.log2(self.n) - np.log2(self.get_area(node))

    def map_tau(self, node):
        #  From hyper_default.R
        # last_tau <- 1/(sigma_hat^2) * rep(1:3/10, n_grid/n_value[1])
        # alpha = rep(0.5, n_grid/n_value[3])
        # log(last_tau) + alpha * total_level * log(2),
        tau0 = 1. / self.estimated_sigma**2
        alpha = 0.5
        return 2 ** (-alpha * self.get_level_scaled(node)) * tau0
        # tau0 = 100
        # alpha = 0.01
        # return 2 ** (-alpha * self.get_level_scaled(node)) * tau0
    
    def get_root_node_noise_sd_estimate(self, to_log = False):
        root_node = ((0, self.n_rows), (0, self.n_cols))
        sigma_epsilon = self.node_sigma.get(root_node, 1.0)
        return np.log(sigma_epsilon) if to_log else sigma_epsilon
 
    def calculate_detail_vector(self, region, axis):
        """
        Computes the vector of detail coefficients for every split point along the specified axis.
        Assumes region is not an atom (this function is never called if the region has shape 1x1).
        Also assumes the region is not constant. 
        """
        length = region.shape[axis]
        axis_other = 1 if axis == 0 else 0
        length_other = region.shape[axis_other]

        # Compute the profile along the specified axis
        profile = region.sum(axis=axis_other)

        # Compute cumulative sums and total sum of the profile
        cumulative_sum = np.cumsum(profile)
        total_sum = cumulative_sum[-1]

        # Left partition statistics
        count_l = np.arange(1, length)  # Number of elements in the left partition
        sum_l = cumulative_sum[:-1]  # Cumulative sum up to each split point

        # Right partition statistics
        count_r = length - count_l  # Number of elements in the right partition
        sum_r = total_sum - sum_l  # Sum for the right partition

        # Compute detail coefficients as in the SHAH paper
        detail = np.sqrt(count_r / count_l) * sum_l - np.sqrt(count_l / count_r) * sum_r
        detail /= np.sqrt(length * length_other)

        return detail
        
    def calculate_adaptive_split(self, region, axis):
        """
        Optimized version of calculate_adaptive_split to find the split point along the specified axis
        that minimizes the absolute value of detail coefficient as in the SHAH paper.
        """
        if region.size == 0:
            return 0
        length = region.shape[axis]
        if length < 2:
            return 0

        if self.cut_at_midpoint or length==2:
            return length // 2

        # Find the split point that minimizes the absolute value of detail coefficient
        detail_vector = self.calculate_detail_vector(region, axis)
        optimal_split = np.argmax(np.abs(detail_vector)) + 1  # Add 1 because we exclude the 0-th index

        return optimal_split

    def map_w(self, node, d):
        (row_start, row_end), (col_start, col_end) = node
        region = self.image[row_start:row_end, col_start:col_end]

        is_node_homogeneous = (np.var(region) == 0.)
        if is_node_homogeneous:
            return 0.

        if d == 1:
            node_height = row_end - row_start
            if node_height < 2:
                return 0.
        elif d == 2:
            node_width  = col_end - col_start
            if node_width < 2:
                return 0.
        else:
            raise ValueError("Invalid dimension. Use 1 or 2.")
        
        detail_vector = self.calculate_detail_vector(region, axis=d-1)  
        if len(detail_vector) == 1:
            return detail_vector[0]
        w_d_A = detail_vector[np.argmax(np.abs(detail_vector))]
        return w_d_A

    def map_M_d(self, node, d, to_log=False): 
        # XX Is this ever called if the node cannot be split in dimension d?
        # if self.states_prune[node] == 1:
        #     return 0. if to_log else 1.
        
        w_d_A = self.map_w(node, d)
        sigma_epsilon = self.estimated_sigma
        # sigma_epsilon = self.node_sigma.get(node, 1.0)
        mean = 0
        def map_M_d_s(node, d, s, to_log=False):
            std = sigma_epsilon * np.sqrt(1 + s * self.map_tau(node))
            log_M_d_s_A = norm.logpdf(w_d_A, loc=mean, scale=std)
            # if node == ((0, self.n_rows), (0, self.n_cols)):
            #     print(node, 'd', d, 's', s)
            #     print('log_M_d_s_A', log_M_d_s_A)
            return log_M_d_s_A if to_log else np.exp(log_M_d_s_A)

        log_M_d_s_vec = [map_M_d_s(node, d, s, True) for s in (0,1)]
        psp = self.prior_slab_probability(node)
        if psp == 1.:
            log_M_d_A = log_M_d_s_vec[1]
        elif psp == 0.:
            log_M_d_A = log_M_d_s_vec[0]
        else:
            x = np.log(psp) + log_M_d_s_vec[1]
            y = np.log(1.-psp) + log_M_d_s_vec[0]
            log_M_d_A = self._log_exp_x_plus_exp_y(x, y)
        return log_M_d_A if to_log else np.exp(log_M_d_A)
        
 
    def map_Phi_no_s(self, node, to_log=False):  # XX change name to map_Phi
        """
        Recursively computes the map_Phi value for a given node.
        """
        # print('in map_Phi_no_s()', node)
        if self.is_atom(node):
            return 0. if to_log else 1.  # Terminal node condition
        if node in self.logPhi:
            return self.logPhi[node] if to_log else np.exp(self.logPhi[node])
        if node in self.states_prune and self.states_prune[node] == 1:
            print('self.states_prune[node] == 1 inside map_Phi_no_s()')

        ppp = self.prior_prune_probability(node, 0)
        if ppp == 1:  # to avoid unnecessarily calling map_convenient_product_vector
            log_Phi = self.marginal_likelihood_wavelet_coefficients(node, to_log=True) 
        else:
            log_cpv = self.map_convenient_product_vector_no_s(node, to_log=True) 
            log_shift = np.max(log_cpv)  # can fiddle with this to avoid numerical overflow
            inner_sum = (1.-ppp) * np.sum(np.exp(log_cpv - log_shift))
            if ppp > 0:
                log_ppp = np.log(ppp)
                log_mlwc = self.marginal_likelihood_wavelet_coefficients(node, to_log=True) 
                inner_sum += np.exp(log_ppp + log_mlwc - log_shift)
            log_Phi = log_shift + np.log(inner_sum)
        self.logPhi.update({node: log_Phi})
        return log_Phi if to_log else np.exp(log_Phi)

    def map_convenient_product_vector_no_s(self, node, to_log=False):
        if node in self.states_prune and self.states_prune[node] == 1:
            print('self.states_prune[node] == 1 inside map_convenient_product_vector_no_s()')
        convenient_product_vector = []
        default_val = -np.inf if to_log else 0.0
        pspv = self.prior_split_probability_vec(node) 
        for d in self.divisible_dim:
            # lambda_d = self.prior_split_probability(node, d)
            lambda_d = pspv[d-1]
            if lambda_d == 0:
                convenient_product_vector.append(default_val)
                continue

            children = self.fit_children(node, d)
            if children is None:
                print('inside if children is None')
                convenient_product_vector.append(default_val)
                continue
            left_child, right_child = children
            log_phi_left = self.map_Phi_no_s(left_child, to_log=True)
            log_phi_right = self.map_Phi_no_s(right_child, to_log=True)

            log_M_d = self.map_M_d(node, d, to_log=True)

            val = np.log(lambda_d) + log_M_d + log_phi_left + log_phi_right

            # if node == ((0, self.n_rows), (0, self.n_cols)):
            # print(node, d)
            # print('np.log(lambda_d)', np.log(lambda_d))
            # print('log_M_d', log_M_d)
            # print('log_phi_left', log_phi_left)
            # print('log_phi_right', log_phi_right)

            convenient_product_vector.append(val if to_log else np.exp(val))
        return np.array(convenient_product_vector)

    def marginal_likelihood_wavelet_coefficients(self, node, to_log=False):
        (row_start, row_end), (col_start, col_end) = node
        node_pixels = self.image[row_start:row_end, col_start:col_end].flatten()
        num_pixels = len(node_pixels)
        sum_of_squares = np.var(node_pixels) * num_pixels
        # sum_of_squares = np.sum((node_pixels - np.mean(node_pixels))**2)
        # root_node = ((0, self.n_rows), (0, self.n_cols))
        # sigma_sq = self.node_sigma[root_node]**2
        sigma_sq = self.estimated_sigma ** 2
        log_p0 = - (num_pixels-1) * np.log(2 * np.pi * sigma_sq) / 2 - sum_of_squares / (2 * sigma_sq)
        return log_p0 if to_log else np.exp(log_p0)

    def can_split_node_in_direction(self, node, direction):
        (row_start, row_end), (col_start, col_end) = node
        if direction == 1 and row_end - row_start < 2:
            return False
        if direction == 2 and col_end - col_start < 2:
            return False
        return True

    def prior_split_probability(self, node, d):
        if d not in self.divisible_dim:
            raise ValueError(f"Dimension {d} not in {self.divisible_dim}.")
        if not self.can_split_node_in_direction(node, d):
            return 0.
        num_splittable_dimensions = len(self.divisible_dim)
        lambda_d = 1 / num_splittable_dimensions
        return lambda_d

    def prior_split_probability_vec(self, node):
        pspv = [self.prior_split_probability(node, d) for d in self.divisible_dim]
        pspv_sum = np.sum(pspv)
        if pspv_sum > 0:
            pspv = pspv / pspv_sum
        return pspv

    def posterior_split_probability_no_s(self, node):
        if self.is_atom(node):
            return [0., 0.]
        
        log_conv_prod_vect = self.map_convenient_product_vector_no_s(node, to_log=True)
        # if node == ((0, self.n_rows), (0, self.n_cols)):
        #     print(node)
        #     print('log_conv_prod_vect', log_conv_prod_vect)
        if np.all(log_conv_prod_vect == -np.inf):
            print('log_conv_prod_vect is all -inf')
            if len(log_conv_prod_vect) == 2:
                return [0., 0.]
            elif len(log_conv_prod_vect) == 1:
                print('log_conv_prod_vect is length 1')
                return [0.]
        
        max_log = np.max(log_conv_prod_vect)
        difference = log_conv_prod_vect - max_log
        w = np.exp(difference) # XX np.exp(-750) rounds to 0
        w = w / np.sum(w)
        return w.tolist()

 
    
    def prior_prune_probability(self, node, parent_state, to_log=False): 
        if not self.can_prune_before_max_level:
            return -np.inf if to_log else 0.
        if parent_state == 1 or self.is_atom(node):
            return 0. if to_log else 1.
        
        # val = 1. - 1. / 1.01 ** (self.get_level_scaled(node) + 0.0001)
        val = 0.5   # 2020 Li Ma: "η(A)=η0 for all A"
        return np.log(val) if to_log else val
    
    def posterior_prune_probability(self, node, parent_state, to_log=False): 
        
        log_prior_prune_prob = self.prior_prune_probability(node, parent_state, to_log=True)
        if log_prior_prune_prob == -np.inf:
            return -np.inf if to_log else 0.
        
        if parent_state == 1 or self.is_atom(node) or log_prior_prune_prob == 0.:
            return 0. if to_log else 1.
        
        (row_start, row_end), (col_start, col_end) = node
        is_node_homogeneous = (np.var(self.image[row_start:row_end, col_start:col_end]) == 0.)
        if is_node_homogeneous:
            return 0. if to_log else 1.
        
        log_Phi = self.map_Phi_no_s(node, to_log=True)
        log_post_prune_prob = log_prior_prune_prob
        log_post_prune_prob += self.marginal_likelihood_wavelet_coefficients(node, to_log=True)
        log_post_prune_prob -= log_Phi
        # print(node, 
        #       'log_priorpp', log_prior_prune_prob, 
        #       'log_mlwc', self.marginal_likelihood_wavelet_coefficients(node, to_log=True), 
        #       'log_Phi', log_Phi) # somehow log_Phi is so much larger than mlwc that large priorpp doesn't matter
        
        return log_post_prune_prob if to_log else np.exp(log_post_prune_prob)

    def prior_slab_probability(self, node):
        return 1.0 / (1.03 ** self.get_level_scaled(node))

    def posterior_slab_probability(self, node, d):
        p_prior = self.prior_slab_probability(node)
        if p_prior == 1. or p_prior == 0.:
            return p_prior
        log_M_vec = [self.map_M_d(node, d, to_log=True) for s in (0, 1)]
        return p_prior / (p_prior + (1 - p_prior) * np.exp(log_M_vec[0] - log_M_vec[1]))

    def _normalize_x_and_y(self, log_x, log_y):
        return [1 / (1 + np.exp(log_y - log_x)), 1 / (1 + np.exp(log_x - log_y))]

    def reconstruct_image(self):
        reconstructed_img = np.zeros_like(self.image, dtype=float) + self.mean_pixel_value
        # print(reconstructed_img)

        for level in range(self.max_level):
            for node in self.partitions[level]:
                if self.is_atom(node):
                    continue
                (row_start, row_end), (col_start, col_end) = node
                node_height = row_end - row_start
                node_width  = col_end - col_start
                area = node_height * node_width
                for d in self.divisible_dim:
                    if (d == 1 and node_height < 2) or (d == 2 and node_width < 2):  # if the node cannot be split in direction d
                        continue
                    children = self.fit_children(node, d)
                    if children is None:  # if the node cannot be split in direction d
                        continue
                    left_child, right_child = children
                    if left_child not in self.partitions[level + 1]:  # if the tree does not split in direction d
                        continue
                    left_area = self.get_area(left_child)
                    right_area = self.get_area(right_child)
                    w_d_A = self.map_w(node, d)
                    if w_d_A == 0.:
                        continue
                    w_d_A_scaled_left =  w_d_A / np.sqrt(area * left_area / right_area) 
                    w_d_A_scaled_right = w_d_A / np.sqrt(area * right_area / left_area) 
                    midpoint = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=d-1)

                    if d == 1:
                        split_point = row_start + midpoint
                        reconstructed_img[row_start:split_point, col_start:col_end] += w_d_A_scaled_left
                        reconstructed_img[split_point:row_end, col_start:col_end] -= w_d_A_scaled_right

                    elif d == 2:
                        split_point = col_start + midpoint
                        reconstructed_img[row_start:row_end, col_start:split_point] += w_d_A_scaled_left
                        reconstructed_img[row_start:row_end, split_point:col_end] -= w_d_A_scaled_right
                    # print('w_d_A_scaled_left', w_d_A_scaled_left, 'w_d_A_scaled_right', w_d_A_scaled_right)
                    # print(reconstructed_img)

        return reconstructed_img

