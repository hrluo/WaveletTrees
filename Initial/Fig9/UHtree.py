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
    def propose_local_change_v2(self, tree_root):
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
        5. Compute the difference between the log posteriors of the 
           proposed tree and the current tree. 
           (This calculation is easier to do inside of this function since 
           it has access to the node being acted on.)

        Returns:
          new_tree                 (Node) : The newly proposed partition tree
          proposed_lp - current_lp (float): The difference in log-posteriors
        """
        new_tree   = self.copy_tree(tree_root)
        all_nodes  = self.collect_all_nodes(new_tree)
        move = random.choice(["grow", "prune"])

        if move == "prune":
            prune_cands = [nd for nd in all_nodes
                        if (not nd.is_leaf)
                        and all(ch.is_leaf for ch in nd.children)]
            if prune_cands:
                target = random.choice(prune_cands)
                target.depth = self.node_depth(new_tree, target)
                current_lp = self.log_posterior_v2(target)
                self._attempt_prune(target)
                self.proposed_move.append("prune")
                proposed_lp = self.log_posterior_v2(target)

                log_MH_ratio = proposed_lp - current_lp
                # grow_cands_proposed = [nd for nd in self.collect_all_nodes(new_tree) 
                #                 if nd.is_leaf 
                #                 and self.node_depth(new_tree, nd) < self.max_level]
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
            target.depth = self.node_depth(new_tree, target)
            current_lp = self.log_posterior_v2(target)
            proposed_depth = target.depth + 1
            self._attempt_split(target)
            self.proposed_move.append("grow")
            proposed_lp = self.log_posterior_v2(target)
            new_tree.depth = proposed_depth

            log_MH_ratio = proposed_lp - current_lp
            # all_nodes_proposed = self.collect_all_nodes(new_tree)
            # prune_cands_proposed = [nd for nd in all_nodes_proposed
            #             if (not nd.is_leaf)
            #             and all(ch.is_leaf for ch in nd.children)]
            is_prune_cand_proposed = [(not nd.is_leaf)
                                      and all(ch.is_leaf for ch in nd.children)
                                      for nd in self.collect_all_nodes(new_tree)]
            log_MH_ratio += np.log(len(grow_cands) / np.sum(is_prune_cand_proposed))
            return new_tree, log_MH_ratio

        # if reach here, no legal move, but this should never be the case
        self.proposed_move.append("nothing")
        print(move)
        print(all_nodes)
        print("propose_local_change: nothing")
        return new_tree, 0., None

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
