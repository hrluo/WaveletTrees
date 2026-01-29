import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math, random
from collections import deque, defaultdict

# --------------------------
# Minimal Node (unchanged)
# --------------------------
class Node:
    __slots__ = (
        "row_start","row_end","col_start","col_end",
        "split_dim","split_loc","depth","children","is_leaf","eta","p_dim","p_k"
    )
    def __init__(self, r0, r1, c0, c1):
        self.row_start = r0; self.row_end = r1
        self.col_start = c0; self.col_end = c1
        self.split_dim = None
        self.split_loc = None
        self.depth     = None
        self.children  = []
        self.is_leaf   = True
        self.eta       = None
        self.p_dim     = None
        self.p_k       = None

    def height(self): return self.row_end - self.row_start
    def width(self):  return self.col_end - self.col_start
    def area(self):   return self.height() * self.width()

    def __repr__(self):
        eta_str = f"{self.eta:.3f}" if self.eta is not None else "None"
        p_dim_str = f"{self.p_dim:.3f}" if self.p_dim is not None else "None"
        p_k_str = f"{self.p_k:.3f}" if self.p_k is not None else "None"
        return (f"Node(r=[{self.row_start},{self.row_end}), c=[{self.col_start},{self.col_end}), "
                f"leaf={self.is_leaf}, depth={self.depth}, eta={eta_str}, p_dim={p_dim_str}, p_k={p_k_str}, "
                f"dim={self.split_dim}, loc={self.split_loc})")


# ===========================================================
# Unified Bayes CART with UH details — Laplace OR Spike–Slab
#  - likelihood: "laplace" or "spike_slab"
#  - balanced: midpoint-only splits (balanced BH-style)
#  - FULLY BAYESIAN hyperparameters: pi and c (tau_mult or laplace_scale_mult)
# ===========================================================
class BayesianUHCart:
    def __init__(self,
                 image,
                 *,
                 likelihood="laplace",      # "laplace" or "spike_slab"
                 max_level=None,
                 # Bayes CART depth prior
                 alpha=0.99, beta=1.0,
                 min_pixels_per_leaf=4,
                 # Unified mixing params (aliases kept for back-compat)
                 pi=None,                   # mixture/edge probability
                 tau_mult=None,             # spike–slab slab tau multiplier (global c_tau)
                 laplace_scale_mult=None,   # Laplace scale multiplier (global c_L)
                 slab_pi=None, slab_tau_mult=None, mix_pi=None,
                 # MCMC
                 num_mcmc_samples=4000,
                 seed=431,
                 balanced=False,
                 # ------- NEW: Fully Bayesian hyperparameters -------
                 learn_hypers=True,               # toggle Bayesian updates
                 a_pi=2.0, b_pi=5.0,              # Beta prior on pi
                 c_prior_mu=0.0, c_prior_sd=1.0,  # LogNormal prior on c>0: log c ~ N(mu, sd^2)
                 c_rw_sd=0.15,                     # RW-MH step size on log c,
                 mad_multiplier=1.0, 
                 split_loc_hyper=0.0  # set to 0.0 to get uniform prior on split locations
                 ):
        """
        likelihood:
          - "laplace": mixture of N(0, σ_w^2) and Laplace(0, b), b = laplace_scale_mult * σ_w
          - "spike_slab": mixture of N(0, σ_w^2) and N(0, σ_w^2 + τ^2), τ = tau_mult * σ_w
        """
        # accept grayscale from RGB
        if image.ndim == 3:
            image = image.mean(axis=2)
        self.image = image
        self.n_rows, self.n_cols = image.shape
        self.n = self.n_rows * self.n_cols
        self.image_noise_est = self._mad_sigma(image.ravel(), mad_multiplier=1.0)

        # model choice
        likelihood = likelihood.lower().strip()
        if likelihood not in ("laplace", "spike_slab"):
            raise ValueError("likelihood must be 'laplace' or 'spike_slab'")
        self.likelihood = likelihood

        self.shrink_weight = 1.0

        # prior depth params
        self.alpha = float(alpha)
        self.beta  = float(beta)
        self.min_pixels_per_leaf = int(min_pixels_per_leaf)

        # resolve unified vs legacy parameter names
        if pi is None:
            if self.likelihood == "spike_slab":
                pi = slab_pi if slab_pi is not None else 0.35
            else:
                pi = mix_pi if mix_pi is not None else 0.40
        self.pi = float(pi)

        if tau_mult is None:
            tau_mult = slab_tau_mult if slab_tau_mult is not None else 3.0
        self.tau_mult = float(tau_mult)

        if laplace_scale_mult is None:
            laplace_scale_mult = 3.0
        self.laplace_scale_mult = float(laplace_scale_mult)

        # MCMC
        self.num_mcmc_samples = int(num_mcmc_samples)
        self.seed = int(seed)
        random.seed(self.seed)

        self.balanced = bool(balanced)
        
        # limit depth
        if max_level is None:
            self.max_level = int(math.log2(max(1, self.n_rows))) + int(math.log2(max(1, self.n_cols)))
        else:
            self.max_level = int(max_level)

        # start tree
        self.root = Node(0, self.n_rows, 0, self.n_cols)
        self.root.depth = 0
        self.root.eta   = self.compute_eta(self.root.depth)

        # MCMC bookkeeping
        self.chain_partitions = []
        self.was_accepted = []
        self.proposed_move = []
        self.pi_trace = []
        self.c_trace  = []

        # Acceptance tracking
        self.node_proposals = defaultdict(int)
        self.node_accepts  = defaultdict(int)
        self.node_depth_snapshot = {}
        self.node_area_snapshot  = {}

        self.best_tree = None
        self.best_logpost = -np.inf

        # ---- NEW: hyper learning controls ----
        self.learn_hypers = bool(learn_hypers)
        self.a_pi = float(a_pi); self.b_pi = float(b_pi)
        self.c_prior_mu = float(c_prior_mu); self.c_prior_sd = float(c_prior_sd)
        self.c_rw_sd = float(c_rw_sd)

        self.mad_multiplier = mad_multiplier
        self.split_loc_hyper = split_loc_hyper

        m = 150
        k = 2
        im_max = np.max(image)
        im_min = np.min(image)
        self.mu_mu  = (im_max + im_min) / (2 * m)
        self.sig_mu = (im_max - im_min) / (2 * k * np.sqrt(m))

        self.estimated_sigma = self._estimate_image_noise(image)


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

    # ---------------------
    # Prior and utilities
    # ---------------------
    def _key(self, nd):
        return (nd.row_start, nd.row_end, nd.col_start, nd.col_end)

    def compute_eta(self, depth):
        # Pr(split at depth d) = min(0.999, alpha / (1+d)^beta)
        # return min(0.999, self.alpha / ((1.0 + depth) ** self.beta))
        return min(0.999, self.alpha * (self.beta ** depth))

    def collect_all_nodes(self, root):
        out, stack = [], [root]
        while stack:
            nd = stack.pop()
            out.append(nd)
            stack.extend(nd.children)
        return out

    def get_leaves(self, root):
        return [nd for nd in self.collect_all_nodes(root) if nd.is_leaf]

    def get_prune_candidates(self, root):
        return [nd for nd in self.collect_all_nodes(root)
                if (not nd.is_leaf) and all(ch.is_leaf for ch in nd.children)]

    def get_change_point_candidates(self, root):
        cands = []
        for nd in self.get_prune_candidates(root):
            dim = nd.split_dim
            if dim is None: continue
            valid = self._valid_split_indices(nd, dim)
            k_cur = (nd.split_loc - nd.row_start) if dim == 1 else (nd.split_loc - nd.col_start)
            if any(k != k_cur for k in valid):      # will be empty when balanced (single k)
                cands.append(nd)
        return cands

    def get_change_dim_candidates(self, root):
        cands = []
        for nd in self.get_prune_candidates(root):
            other = 2 if nd.split_dim == 1 else 1
            if self._can_split(nd, other):
                cands.append(nd)
        return cands

    def copy_tree(self, root):
        def clone(nd):
            new_nd = Node(nd.row_start, nd.row_end, nd.col_start, nd.col_end)
            new_nd.split_dim = nd.split_dim
            new_nd.split_loc = nd.split_loc
            new_nd.is_leaf   = nd.is_leaf
            new_nd.depth     = nd.depth
            new_nd.eta       = nd.eta
            new_nd.p_dim     = nd.p_dim
            new_nd.p_k       = nd.p_k
            for ch in nd.children:
                new_nd.children.append(clone(ch))
            return new_nd
        return clone(root)

    def _node_depth_from_root(self, root, target):
        q = deque([(root, 0)])
        while q:
            nd, d = q.popleft()
            if nd is target: return d
            for ch in nd.children: q.append((ch, d+1))
        return 0

    def log_prior_tree(self, root):
        val = 0.0
        for nd in self.collect_all_nodes(root):
            eta = self.compute_eta(nd.depth if nd.depth is not None else 0)
            nd.eta = eta
            # val += math.log((1.0 - eta) + 1e-30) if nd.is_leaf else math.log(eta + 1e-30)
            if nd.is_leaf:
                val += math.log((1.0 - eta) + 1e-30)
            else:
                val += math.log(eta + 1e-30) #  + math.log(nd.p_dim + 1e-30) + math.log(nd.p_k + 1e-30)
        return val

    # ---------------------
    # UH details & splits
    # ---------------------
    @staticmethod
    def _detail_vector(region, axis):
        length = region.shape[axis]
        if length < 2:
            return np.array([], dtype=float)
        other = 1 if axis == 0 else 0
        profile = region.sum(axis=other)
        cumsum  = np.cumsum(profile)
        total   = cumsum[-1]
        count_l = np.arange(1, length)
        sum_l   = cumsum[:-1]
        count_r = length - count_l
        sum_r   = total - sum_l
        detail  = np.sqrt(count_r/count_l)*sum_l - np.sqrt(count_l/count_r)*sum_r
        denom   = math.sqrt(length * region.shape[other])
        return detail/denom

    def _valid_split_indices(self, node, dim):
        h, w = node.height(), node.width()
        if dim == 1:
            length = h
            area_L  = lambda k: k * w
            area_R  = lambda k: (h - k) * w
        else:
            length = w
            area_L  = lambda k: h * k
            area_R  = lambda k: h * (w - k)
        if length < 2:
            return []
        if self.balanced:
            k = length // 2  # midpoint
            if k < 1 or k > length - 1:
                return []
            return [k] if (area_L(k) >= self.min_pixels_per_leaf and
                           area_R(k) >= self.min_pixels_per_leaf) else []
        # unbalanced: all feasible cuts
        return [k for k in range(1, length)
                if (area_L(k)  >= self.min_pixels_per_leaf) and
                   (area_R(k)  >= self.min_pixels_per_leaf)]
    
    def _num_valid_split_indices(self, node, dim):
        return len(self._valid_split_indices(node, dim))
    
    def _can_split(self, node, dim):
        can_split = (len(self._valid_split_indices(node, dim)) > 0)
        return can_split

    # ------------------------------
    # Uniform proposal samplers
    # ------------------------------
    # def _sample_axis_and_k_uniform(self, node):
    #     feas_dims = [d for d in (1,2) if self._can_split(node, d)]
    #     if not feas_dims:
    #         return None, None, 0.0, 0.0
    #     dim = random.choice(feas_dims)
    #     p_dim = 1.0 / len(feas_dims)
    #     valid_k = self._valid_split_indices(node, dim)
    #     k = random.choice(valid_k)
    #     p_k = 1.0 / len(valid_k)               # = 1.0 when balanced (single k)
    #     return dim, k, p_dim, p_k

    def _prior_rule_vec(self, node, dim, valid_k=None):  # From 2024 Awaya Ma JASA, Eq (2)
        if valid_k is None:
            valid_k = self._valid_split_indices(node, dim)  # Elements should be strictly increasing
        log_p = [-self.split_loc_hyper * node.area() * 
                 np.abs(l / (len(valid_k)+1) - 0.5) for l in valid_k]
        probs = np.exp(log_p)
        return probs / np.sum(probs)

    def _prior_rule_single(self, node, dim, valid_k=None):  # From 2024 Awaya Ma JASA, Eq (2)
        probs = self._prior_rule_valid(node, dim, valid_k)
        return probs / np.sum(probs)
    
    def _sample_axis_and_k(self, node):
        feas_dims = [d for d in (1,2) if self._can_split(node, d)]
        if not feas_dims:
            return None, None, 0.0, 0.0
        dim = random.choice(feas_dims)
        p_dim = 1.0 / len(feas_dims)
        k, p_k = self._sample_k_given_axis(node, dim)
        return dim, k, p_dim, p_k
    
    def _sample_k_given_axis(self, node, dim):
        valid_k = self._valid_split_indices(node, dim)  # Elements should be strictly increasing
        probs = self._prior_rule_vec(node, dim, valid_k)
        k = np.random.choice(valid_k, size=1, p=probs)[0]
        p_k = probs[k-valid_k[0]]               # = 1.0 when balanced (single k)
        return k, p_k

    def _sample_k_uniform_excluding(self, node, dim, avoid_k):
        valid_k = self._valid_split_indices(node, dim)
        if not valid_k: return None, 0.0
        if avoid_k in valid_k and len(valid_k) > 1:
            choices = [kk for kk in valid_k if kk != avoid_k]
            k = random.choice(choices)
            p = 1.0 / len(choices)
            return k, p
        k = random.choice(valid_k)
        p = 1.0 / len(valid_k)
        return k, p

    def _p_dim_uniform_excluding(self, node, exclude_dim, choose_dim):
        feas = [d for d in (1,2) if self._can_split(node, d) and d != exclude_dim]
        if choose_dim not in feas or len(feas) == 0:
            return 0.0
        return 1.0 / len(feas)

    def _p_k_uniform_given_dim(self, node, dim, k):
        valid_k = self._valid_split_indices(node, dim)
        if k not in valid_k or len(valid_k) == 0:
            return 0.0
        return 1.0 / len(valid_k)              # = 1.0 when balanced

    # ---- apply moves ----
    def _attempt_split(self, node):

        dim, k, p_dim, p_k = self._sample_axis_and_k(node)
        if dim is None:
            return False, None, None
        if dim == 1:
            gloc = node.row_start + k
            c1 = Node(node.row_start, gloc, node.col_start, node.col_end)
            c2 = Node(gloc, node.row_end, node.col_start, node.col_end)
        else:
            gloc = node.col_start + k
            c1 = Node(node.row_start, node.row_end, node.col_start, gloc)
            c2 = Node(node.row_start, node.row_end, gloc, node.col_end)
        
        mean_1 = self.node_mean(c1); mean_2 = self.node_mean(c2)
        count_1 = c1.area(); count_2 = c2.area(); count_node = node.area()
        w_abs = np.sqrt(count_1 * count_2 / count_node) * np.abs(mean_1 - mean_2)
        b = 0.01
        # if np.abs(w) < b * np.sqrt(2 * np.log(node.area())) * self.image_noise_est:
        # print(f"est_sig {self.estimated_sigma}  np.var(self.image) {np.var(self.image):.4f}  w_abs {w_abs}")
        if w_abs < b * np.sqrt(2 * np.log(self.n)):
            # print(f"w_abs too small to split.  est_sig {self.estimated_sigma}  np.var(self.image) {np.var(self.image)}  w_abs {w_abs}")
            ####################print(f"w_abs too small to split.  np.var(self.image) {np.var(self.image):.4f}  w_abs {w_abs:.6f}")
            return False, None, None

        node.split_dim = dim; node.split_loc = gloc
        node.is_leaf = False
        node.p_dim = p_dim; node.p_k = p_k
        c1.depth = node.depth + 1; c2.depth = node.depth + 1
        c1.eta = self.compute_eta(c1.depth); c2.eta = self.compute_eta(c2.depth)
        node.children = [c1, c2]
        return True, p_dim, p_k

    def _attempt_prune(self, node):
        node.is_leaf   = True
        node.split_dim = None
        node.split_loc = None
        node.p_dim     = None
        node.p_k       = None
        node.children  = []

    def _attempt_change_point(self, node):
        dim = node.split_dim
        if dim is None: return False, None
        k_cur = (node.split_loc - node.row_start) if dim == 1 else (node.split_loc - node.col_start)
        k_new, p_k_new = self._sample_k_uniform_excluding(node, dim, avoid_k=k_cur)
        if k_new is None: return False, None
        if dim == 1:
            gloc = node.row_start + k_new
            c1 = Node(node.row_start, gloc, node.col_start, node.col_end)
            c2 = Node(gloc, node.row_end, node.col_start, node.col_end)
        else:
            gloc = node.col_start + k_new
            c1 = Node(node.row_start, node.row_end, node.col_start, gloc)
            c2 = Node(node.row_start, node.row_end, gloc, node.col_end)
        node.split_loc = gloc
        node.children = [c1, c2]
        for ch in node.children:
            ch.depth = node.depth + 1
            ch.eta = self.compute_eta(ch.depth)
        return True, p_k_new

    def _attempt_change_dim(self, node):
        cur_dim = node.split_dim
        other = 2 if cur_dim == 1 else 1
        p_dim_new = self._p_dim_uniform_excluding(node, exclude_dim=cur_dim, choose_dim=other)
        if p_dim_new == 0.0: return False, None, None
        k_new, p_k_new = self._sample_k_uniform_excluding(node, other, avoid_k=None)
        if k_new is None: return False, None, None

        if other == 1:
            gloc = node.row_start + k_new
            c1 = Node(node.row_start, gloc, node.col_start, node.col_end)
            c2 = Node(gloc, node.row_end, node.col_start, node.col_end)
        else:
            gloc = node.col_start + k_new
            c1 = Node(node.row_start, node.row_end, node.col_start, gloc)
            c2 = Node(node.row_start, node.row_end, gloc, node.col_end)
        node.split_dim = other
        node.split_loc = gloc
        node.children = [c1, c2]
        for ch in node.children:
            ch.depth = node.depth + 1
            ch.eta = self.compute_eta(ch.depth)
        return True, p_dim_new, p_k_new

    # ------------------------------
    # UH reconstruction (from leaf means)
    # ------------------------------
    def node_sum(self, node):
        r0, r1, c0, c1 = node.row_start, node.row_end, node.col_start, node.col_end
        data = self.image[r0:r1, c0:c1]
        return float(np.sum(data))
    
    def node_mean(self, node):
        r0, r1, c0, c1 = node.row_start, node.row_end, node.col_start, node.col_end
        data = self.image[r0:r1, c0:c1]
        return float(np.mean(data))
    
    def build_leaf_mean_image(self, root=None):
        if root is None: root = self.root
        img = np.zeros_like(self.image, dtype=float)
        for leaf in self.get_leaves(root):
            r0, r1, c0, c1 = leaf.row_start, leaf.row_end, leaf.col_start, leaf.col_end
            data = self.image[r0:r1, c0:c1]
            if data.size == 0:
                continue
            img[r0:r1, c0:c1] = float(np.mean(data))
        return img

    def reconstruct_uh(self, root=None, from_leaf_means: bool = True):
        """
        UH reconstruction via the analytic (no sqrt) update:
            start at a constant = root mean, then
            for each internal node with children (L,R), add
                L += (mu_L - mu_R) * (A_R / A_parent)
                R -= (mu_L - mu_R) * (A_L / A_parent)

        If from_leaf_means=True, this produces the exact leaf-mean image.
        If False, it yields the UH projection of the original image onto the tree.
        """
        if root is None:
            root = self.root

        # Choose the "source" image we want to reconstruct from.
        # - leaf-means (exact telescoping to the piecewise-constant image), or
        # - the original image (UH projection onto the tree).
        base = self.build_leaf_mean_image(root) if from_leaf_means else self.image

        # Constant baseline = mean over the root region
        mu_root = float(base[root.row_start:root.row_end, root.col_start:root.col_end].mean()) \
                if (root.row_end > root.row_start and root.col_end > root.col_start) else 0.0
        recon = np.full_like(base, mu_root, dtype=float)

        # Traverse the tree and apply the closed-form updates
        stack = [root]
        while stack:
            nd = stack.pop()
            if nd.is_leaf or nd.split_dim is None or len(nd.children) != 2:
                continue

            c1, c2 = nd.children
            A1, A2 = float(c1.area()), float(c2.area())
            A = A1 + A2
            if A1 <= 0 or A2 <= 0 or A <= 0:
                stack.extend(nd.children)
                continue

            r0a, r1a, c0a, c1a = c1.row_start, c1.row_end, c1.col_start, c1.col_end
            r0b, r1b, c0b, c1b = c2.row_start, c2.row_end, c2.col_start, c2.col_end

            # means taken from 'base' to ensure exactness for the selected target
            mu1 = float(base[r0a:r1a, c0a:c1a].mean()) if (r1a > r0a and c1a > c0a) else 0.0
            mu2 = float(base[r0b:r1b, c0b:c1b].mean()) if (r1b > r0b and c1b > c0b) else 0.0
            delta = mu1 - mu2

            if nd.split_dim == 1:  # horizontal cut at row 'sp'
                sp = nd.split_loc
                # Left/top child region (rows r0..sp-1)
                recon[nd.row_start:sp, nd.col_start:nd.col_end] += delta * (A2 / A)
                # Right/bottom child region (rows sp..r1-1)
                recon[sp:nd.row_end, nd.col_start:nd.col_end]   -= delta * (A1 / A)
            else:  # vertical cut at col 'sp'
                sp = nd.split_loc
                recon[nd.row_start:nd.row_end, nd.col_start:sp] += delta * (A2 / A)
                recon[nd.row_start:nd.row_end, sp:nd.col_end]   -= delta * (A1 / A)

            stack.extend(nd.children)

        return recon


    # ------------------------------
    # Likelihoods (UH detail)
    # ------------------------------
    @staticmethod
    #def _mad_sigma(vec, mad_multiplier=1.0):
    #    if vec.size == 0:
    #        return 1.0
    #    med = np.median(vec)
    #    mad = np.median(np.abs(vec - med))
    #    return max(mad / 0.6745, 1e-8) * mad_multiplier 
    def _mad_sigma(vec, trim=0.05, mad_multiplier=1.0):
        vec = np.asarray(vec)
        if vec.size == 0:
            return 1.0
        av = np.abs(vec)
        k = int((1.0 - trim) * av.size)
        if k <= 0:
            return 1.0
        cutoff = np.partition(av, k-1)[k-1]
        av_trim = av[av <= cutoff]
        med = np.median(av_trim)
        return max(med / 0.6745, 1e-8) * mad_multiplier  


    @staticmethod
    def _logN0(x, var):
        return -0.5*(math.log(2*math.pi*var) + (x*x)/var)

    @staticmethod
    def _logLap0(x, scale):
        return -math.log(2.0*scale) - abs(x)/scale
    
    def _get_w_and_sigma_w(self, node):
        if node.is_leaf or node.split_dim is None:
            return None, None
        r0, r1, c0, c1 = node.row_start, node.row_end, node.col_start, node.col_end
        region = self.image[r0:r1, c0:c1]
        axis = node.split_dim - 1
        dvec = self._detail_vector(region, axis)
        if dvec.size == 0:
            return None, None
        local_split = (node.split_loc - r0) if node.split_dim == 1 else (node.split_loc - c0)
        idx = max(1, min(dvec.size, local_split)) - 1
        w = float(dvec[idx])
        sigma_w = self._mad_sigma(dvec, self.mad_multiplier)
        return w, sigma_w

    def _internal_detail_loglik_node_spikeslab(self, node):
        w, sigma_w = self._get_w_and_sigma_w(node)
        if w is None:
            return 0.0
        pi  = self.pi
        # *** scale the slab by the current component's shrink weight ***
        c_eff = float(getattr(self, "shrink_weight", 1.0)) * float(self.tau_mult)
        v0 = sigma_w**2
        v1 = v0 + (c_eff * sigma_w)**2
        if pi < 1e-12:
            return self._logN0(w, v0)
        if pi > 1.0 - 1e-12:
            return self._logN0(w, v1)
        a = math.log(1.0 - pi) + self._logN0(w, v0)
        b = math.log(pi)        + self._logN0(w, v1)
        m = max(a, b)
        return m + math.log(math.exp(a - m) + math.exp(b - m) + 1e-300)

    def _internal_detail_loglik_node_lapmix(self, node):
        w, sigma_w = self._get_w_and_sigma_w(node)
        if w is None:
            return 0.0
        pi = self.pi
        # *** scale the Laplace scale by shrink weight ***
        c_eff = float(getattr(self, "shrink_weight", 1.0)) * float(self.laplace_scale_mult)
        b  = c_eff * sigma_w
        v0 = sigma_w**2
        if pi < 1e-12:
            return self._logN0(w, v0)
        if pi > 1.0 - 1e-12:
            return self._logLap0(w, b)
        a  = math.log(1.0 - pi) + self._logN0(w, v0)
        bL = math.log(pi)        + self._logLap0(w, b)
        m = max(a, bL)
        return m + math.log(math.exp(a - m) + math.exp(bL - m) + 1e-300)

    def log_detail_likelihood(self, root):
        f = (self._internal_detail_loglik_node_spikeslab
             if self.likelihood == "spike_slab"
             else self._internal_detail_loglik_node_lapmix)
        return sum(f(nd) for nd in self.collect_all_nodes(root) if not nd.is_leaf)

    def log_posterior(self, root):
        return self.log_prior_tree(root) + self.log_detail_likelihood(root)

    # ------------------------------
    # FULLY BAYESIAN hyperparameter updates (NEW)
    # ------------------------------
    def _internal_node_stats(self, root):
        """
        Collect stats for all internal (split) nodes under `root`.

        Returns:
            nodes : list[Node]          # internal nodes in traversal order
            w_list: list[float]         # UH detail coefficient at the node's split
            s_list: list[float]         # MAD-based sigma_w for that node
        """
        nodes, w_list, s_list = [], [], []
        for nd in self.collect_all_nodes(root):
            if nd.is_leaf or nd.split_dim is None:
                continue
            w, sigma = self._get_w_and_sigma_w(nd)
            if (w is not None) and (sigma is not None) and (sigma > 0):
                nodes.append(nd)
                w_list.append(float(w))
                s_list.append(float(sigma))
        return nodes, w_list, s_list

    @staticmethod
    def _logsumexp2(a, b):
        # vectorized logsumexp for two arrays/scalars
        a = np.asarray(a); b = np.asarray(b)
        m = np.maximum(a, b)
        return m + np.log(np.exp(a - m) + np.exp(b - m) + 1e-300)

    def _bayesian_update_hypers(self, root, mh_steps=1):
        """
        Fully Bayesian updates each iteration:
        - sample z_i | w_i, pi, c       (latent edge indicators)
        - sample pi  | z                (Beta)
        - sample c   | z, w             (RW-MH on log c)
        Also records per-node posterior edge probabilities and sampled z.

        Side effects:
        - self.pi updated
        - self.tau_mult or self.laplace_scale_mult updated (depending on likelihood)
        - self.node_edge_prob[(r0,r1,c0,c1)] = P(z=1 | w, pi, c)
        - self.node_edge_latent[(r0,r1,c0,c1)] = sampled z ∈ {0,1}
        """
        if not self.learn_hypers:
            return

        # Gather stats
        nodes, w_list, s_list = self._internal_node_stats(root)
        N = len(nodes)

        # Always keep dicts available
        if not hasattr(self, "node_edge_prob"):
            self.node_edge_prob = {}
        if not hasattr(self, "node_edge_latent"):
            self.node_edge_latent = {}

        # If no internal nodes: only resample pi from its prior
        if N == 0:
            self.pi = np.random.beta(self.a_pi, self.b_pi)
            return

        w   = np.asarray(w_list, dtype=float)
        sig = np.asarray(s_list, dtype=float)

        # Log-likelihood parts for z | w, pi, c
        logf0 = -0.5 * (np.log(2.0 * np.pi * sig**2) + (w**2) / (sig**2))

        if self.likelihood == "spike_slab":
            c = float(max(1e-8, self.tau_mult))
            var1  = sig**2 * (1.0 + c**2)
            logf1 = -0.5 * (np.log(2.0 * np.pi * var1) + (w**2) / var1)
        else:  # "laplace"
            c = float(max(1e-8, self.laplace_scale_mult))
            b = c * sig
            logf1 = -np.log(2.0 * b) - np.abs(w) / b

        # Responsibilities r = P(z=1 | w, pi, c)
        log_num = np.log(max(self.pi, 1e-16)) + logf1
        log_den = self._logsumexp2(np.log(max(1.0 - self.pi, 1e-16)) + logf0, log_num)
        r = np.exp(log_num - log_den)  # shape (N,), values in (0,1)

        # Sample z ~ Bernoulli(r)
        z = (np.random.rand(N) < r).astype(np.int32)
        nz1 = int(z.sum())

        # Record per-node posteriors in dictionaries keyed by node region
        for nd, ri, zi in zip(nodes, r, z):
            key = self._key(nd)
            self.node_edge_prob[key]   = float(ri)
            self.node_edge_latent[key] = int(zi)

        # Gibbs: pi | z
        self.pi = np.random.beta(self.a_pi + nz1, self.b_pi + (N - nz1))

        # If no edges active, skip c update
        if nz1 == 0:
            return

        # Prior on c (>0): log c ~ N(mu, sd^2)  =>  p(c) ∝ (1/c) exp(- (ln c - mu)^2 / (2 sd^2))
        def logprior_c(c_):
            if c_ <= 0.0:
                return -np.inf
            lc = math.log(c_)
            return -lc - ((lc - self.c_prior_mu) ** 2) / (2.0 * self.c_prior_sd ** 2)

        w1   = w[z == 1]
        sig1 = sig[z == 1]

        if self.likelihood == "spike_slab":
            def loglike_c(c_):
                if c_ <= 0.0:
                    return -np.inf
                var1_ = sig1**2 * (1.0 + c_**2)
                return float(np.sum(-0.5 * (np.log(2.0 * np.pi * var1_) + (w1**2) / var1_)))
            c_curr = float(max(1e-8, self.tau_mult))
        else:  # "laplace"
            def loglike_c(c_):
                if c_ <= 0.0:
                    return -np.inf
                b_ = c_ * sig1
                return float(np.sum(-np.log(2.0 * b_) - np.abs(w1) / b_))
            c_curr = float(max(1e-8, self.laplace_scale_mult))

        def logpost_c(c_):  # unnormalized
            return loglike_c(c_) + logprior_c(c_)

        # RW-MH on log c
        lc = math.log(c_curr)
        for _ in range(int(mh_steps)):
            prop = lc + np.random.normal(0.0, self.c_rw_sd)
            c_prop = math.exp(prop)
            logA = logpost_c(c_prop) - logpost_c(math.exp(lc))
            if np.log(np.random.rand() + 1e-16) < logA:
                lc = prop

        c_new = float(max(1e-8, math.exp(lc)))
        if self.likelihood == "spike_slab":
            self.tau_mult = c_new
        else:
            self.laplace_scale_mult = c_new

    # --- and this small alias for predictions ---
    def reconstruct_image(self, use_map: bool = False, from_leaf_means: bool = True) -> np.ndarray:
        """
        Alias to `reconstruct_uh`. If `use_map=True` and a MAP tree is tracked,
        reconstruct from the best tree seen so far; otherwise use the current state.
        """
        if use_map and (self.best_tree is not None):
            return self.reconstruct_uh(root=self.best_tree, from_leaf_means=from_leaf_means)
        return self.reconstruct_uh(root=self.root, from_leaf_means=from_leaf_means)

    # ------------------------------
    # MCMC with 4 uniform moves + tracking
    # ------------------------------
    def run_mcmc(self):
        """
        Run the MCMC sampler. This version:
        - Records hyperparameter traces (pi and c) at *every* iteration.
        - Keeps the existing tree bookkeeping (chain_partitions, was_accepted, proposed_move).
        - Seeds both Python's 'random' and NumPy RNGs for reproducibility.
        """
        # Ensure reproducibility across both RNGs
        random.seed(self.seed)
        np.random.seed(self.seed)

        current = self.copy_tree(self.root)

        for _ in range(self.num_mcmc_samples):
            # --- propose local tree change ---
            proposed, log_MH, move, key, depth = self._propose_local_change(current)

            # bookkeeping for proposal stats
            if key is not None:
                self.node_proposals[key] += 1
                self.node_depth_snapshot[key] = depth
                r0, r1, c0, c1 = key
                self.node_area_snapshot[key] = (r1 - r0) * (c1 - c0)

            # MH accept/reject
            accept = (np.log(random.random() + 1e-16) < log_MH)
            if accept:
                current = proposed
                if key is not None:
                    self.node_accepts[key] += 1

            # --- fully Bayesian hyperparameter update (pi and c) ---
            self._bayesian_update_hypers(current)

            # --- record hyperparameters *each iteration* ---
            self.pi_trace.append(float(self.pi))
            if self.likelihood == "spike_slab":
                self.c_trace.append(float(self.tau_mult))
            else:
                self.c_trace.append(float(self.laplace_scale_mult))

            # --- keep tree chain bookkeeping (optional; can be thinned externally) ---
            self.chain_partitions.append(self.copy_tree(current))
            self.was_accepted.append(accept)
            self.proposed_move.append(move)

        # finalize root as the last sampled state
        self.root = self.copy_tree(current)


    def posterior_pi_summary(self, burnin_frac=0.5, thin=10):
        if not getattr(self, "pi_trace", None):
            raise RuntimeError("No pi_trace found. Run run_mcmc() after adding tracing.")
        start = int(len(self.pi_trace) * burnin_frac)
        trace = self.pi_trace[start::max(1, thin)]
        if len(trace) == 0:
            raise RuntimeError("Empty posterior after burn-in/thinning.")
        arr = np.asarray(trace, dtype=float)
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "q05": float(np.quantile(arr, 0.05)),
            "q50": float(np.quantile(arr, 0.50)),
            "q95": float(np.quantile(arr, 0.95)),
            "n": int(arr.size),
        }


    def _propose_local_change(self, tree_root):
        new_tree = self.copy_tree(tree_root)

        moves = ["grow", "prune"]
        # moves = ["grow", "prune", "change_point", "change_dim"]
        random.shuffle(moves)
        chosen = None
        for mv in moves:
            if mv == "grow":
                leaves_all = [nd for nd in self.collect_all_nodes(new_tree)
                            if nd.is_leaf and nd.depth < self.max_level]
                grow_cands = [nd for nd in leaves_all
                            if self._can_split(nd, 1) or self._can_split(nd, 2)]
                if grow_cands:
                    chosen = mv; break
            if mv == "prune":
                prune_cands = self.get_prune_candidates(new_tree)
                if prune_cands:
                    chosen = mv; break
            if mv == "change_point":
                chpt_cands = self.get_change_point_candidates(new_tree)
                if chpt_cands:
                    chosen = mv; break
            if mv == "change_dim":
                chdim_cands = self.get_change_dim_candidates(new_tree)
                if chdim_cands:
                    chosen = mv; break

        if chosen is None:
            return new_tree, 0.0, "nothing", None, None

        move_prob = 0.5  # intended selection prob per move

        # ----- GROW -----
        if chosen == "grow":
            target = random.choice(grow_cands)
            key = self._key(target)
            target.depth = self._node_depth_from_root(new_tree, target)
            current_lp = self.log_posterior(target)

            ok, p_dim, p_k = self._attempt_split(target)
            if not ok:
                return new_tree, -np.inf, "grow", key, target.depth

            proposed_lp = self.log_posterior(target)
            lp_diff = proposed_lp - current_lp

            prune_cands_prop = self.get_prune_candidates(new_tree)
            log_q_new_to_old = -np.log(max(1, len(prune_cands_prop)))
            log_q_old_to_new = (-np.log(max(1, len(grow_cands)))
                                + np.log(max(p_dim, 1e-30))
                                + np.log(max(p_k, 1e-30)))
            log_MH = lp_diff + log_q_new_to_old - log_q_old_to_new
            return new_tree, log_MH, "grow", key, target.depth

        # ----- PRUNE -----
        if chosen == "prune":
            target = random.choice(prune_cands)
            key = self._key(target)
            target.depth = self._node_depth_from_root(new_tree, target)
            current_lp = self.log_posterior(target)

            r0, r1, c0, c1 = target.row_start, target.row_end, target.col_start, target.col_end
            merged_node = target
            dim_rev = target.split_dim
            if dim_rev is None:
                return new_tree, -np.inf, "prune", key, target.depth
            k_rev = (target.split_loc - r0) if dim_rev == 1 else (target.split_loc - c0)

            self._attempt_prune(target)
            proposed_lp = self.log_posterior(target)

            grow_cands_prop = [nd for nd in self.get_leaves(new_tree) if nd.depth < self.max_level
                            and (self._can_split(nd, 1) or self._can_split(nd, 2))]
            p_dim_rev = 1.0 / max(1, sum(self._can_split(merged_node, d) for d in (1, 2)))
            p_k_rev = self._p_k_uniform_given_dim(merged_node, dim_rev, k_rev)

            q_old_to_new = move_prob * (1.0 / max(1, len(prune_cands)))
            q_new_to_old = (move_prob * (1.0 / max(1, len(grow_cands_prop)))
                            * max(p_dim_rev, 1e-30) * max(p_k_rev, 1e-30))
            log_MH = (proposed_lp - current_lp) + math.log(q_new_to_old + 1e-300) - math.log(q_old_to_new + 1e-300)
            return new_tree, log_MH, "prune", key, merged_node.depth

        return new_tree, 0.0, "nothing", None, None


    # ---------- posterior summaries ----------
    def _iter_trees(self, burnin_frac: float = 0.5, thin: int = 10):
        """Yield thinned post-burnin trees from the chain."""
        trees = getattr(self, "chain_partitions", [])
        if not trees:
            raise RuntimeError("No chain available. Call run_mcmc() first.")
        start = int(len(trees) * burnin_frac)
        for i in range(start, len(trees), max(1, thin)):
            yield trees[i]

    def posterior_image_summary(
        self,
        burnin_frac: float = 0.5,
        thin: int = 10,
        from_leaf_means: bool = True,
        quantiles=(0.025, 0.975),
    ):
        samples = []
        for root in self._iter_trees(burnin_frac, thin):
            recon = self.reconstruct_uh(root=root, from_leaf_means=from_leaf_means)
            samples.append(recon)

        stack = np.stack(samples, axis=0)
        mean  = stack.mean(axis=0)
        std   = stack.std(axis=0)
        qlo   = np.quantile(stack, quantiles[0], axis=0)
        qhi   = np.quantile(stack, quantiles[1], axis=0)
        return {"mean": mean, "std": std, "qlo": qlo, "qhi": qhi}

    def map_tree(self, burnin_frac: float = 0.5, thin: int = 10):
        best_lp = -np.inf
        best = None
        for root in self._iter_trees(burnin_frac, thin):
            lp = self.log_posterior(root)
            if lp > best_lp:
                best_lp = lp
                best = self.copy_tree(root)
        self.best_tree = best
        self.best_logpost = best_lp
        return best

    def posterior_split_heatmaps(self, burnin_frac: float = 0.5, thin: int = 10):
        H = np.zeros((self.n_rows - 1, self.n_cols), dtype=float)
        V = np.zeros((self.n_rows, self.n_cols - 1), dtype=float)
        n = 0

        for root in self._iter_trees(burnin_frac, thin):
            n += 1
            stack = [root]
            while stack:
                nd = stack.pop()
                if not nd.is_leaf and nd.split_dim is not None:
                    r0, r1, c0, c1 = nd.row_start, nd.row_end, nd.col_start, nd.col_end
                    if nd.split_dim == 1:  # horizontal cut at row 'sp'
                        sp = nd.split_loc
                        rr = sp - 1
                        if 0 <= rr < self.n_rows - 1:
                            H[rr, c0:c1] += 1.0
                    else:  # vertical cut at col 'sp'
                        sp = nd.split_loc
                        cc = sp - 1
                        if 0 <= cc < self.n_cols - 1:
                            V[r0:r1, cc] += 1.0
                    stack.extend(nd.children)

        if n > 0:
            H /= n
            V /= n
        return H, V

    def expected_leaf_area_map(self, burnin_frac: float = 0.5, thin: int = 10):
        A = np.zeros((self.n_rows, self.n_cols), dtype=float)
        n = 0
        for root in self._iter_trees(burnin_frac, thin):
            n += 1
            stack = [root]
            while stack:
                nd = stack.pop()
                if nd.is_leaf:
                    r0, r1, c0, c1 = nd.row_start, nd.row_end, nd.col_start, nd.col_end
                    A[r0:r1, c0:c1] += nd.area()
                else:
                    stack.extend(nd.children)
        if n > 0:
            A /= n
        return A

    def posterior_depth_histogram(self, burnin_frac: float = 0.5, thin: int = 10):
        counts = defaultdict(float)
        n = 0
        for root in self._iter_trees(burnin_frac, thin):
            n += 1
            for nd in self.collect_all_nodes(root):
                d = (nd.depth if nd.depth is not None else 0)
                counts[d] += 1.0
        if n > 0:
            for d in list(counts.keys()):
                counts[d] /= n
        return dict(counts)

    # ------------------------------
    # Reporting / inspection
    # ------------------------------
    def report_acceptance_rates(self, min_proposals=1, top_k=30, sort_by="rate"):
        rows = []
        for key, n in self.node_proposals.items():
            if n < min_proposals:
                continue
            a = self.node_accepts.get(key, 0)
            d = self.node_depth_snapshot.get(key, None)
            A = self.node_area_snapshot.get(key, None)
            rate = a / n if n > 0 else 0.0
            rows.append({"key": key, "depth": d, "area": A, "proposals": n, "accepts": a, "rate": rate})

        if sort_by == "count":
            rows.sort(key=lambda r: r["proposals"], reverse=True)
        elif sort_by == "area":
            rows.sort(key=lambda r: (r["area"] if r["area"] is not None else -1), reverse=True)
        else:
            rows.sort(key=lambda r: r["rate"], reverse=True)

        print(f"\nPer-node acceptance (min_proposals={min_proposals}, top_k={top_k}, sort_by='{sort_by}')")
        print(" key=(r0,r1,c0,c1)    depth  area   proposals  accepts  rate")
        for r in rows[:top_k]:
            print(f" {r['key']}  {str(r['depth']).rjust(5)}  {str(r['area']).rjust(5)}"
                  f"  {str(r['proposals']).rjust(10)}  {str(r['accepts']).rjust(7)}  {r['rate']:.3f}")
        return rows
    
    def print_tree(self, root=None, depth=0):
        if root is None: root = self.root
        indent = "  " * depth
        print(f"{indent}{root}")
        for c in root.children:
            self.print_tree(c, depth + 1)

    def visualize_partitions(self, root=None, title="Partition Visualization"):
        if root is None: root = self.root
        fig, ax = plt.subplots()
        ax.imshow(self.image, cmap='gray', vmin=self.image.min(), vmax=self.image.max())
        for nd in self.collect_all_nodes(root):
            rect = patches.Rectangle(
                (nd.col_start-0.5, nd.row_start-0.5),
                nd.width(), nd.height(),
                linewidth=1, edgecolor='red', facecolor='none')
            ax.add_patch(rect)
        ax.set_title(title); ax.axis('off'); plt.show()

