import numpy as np
import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random
from scipy.stats import median_abs_deviation
from scipy.stats import bernoulli
from scipy.stats import norm
import time

#import warnings
#warnings.filterwarnings("error")

class ImagePartitionerUH:
    
    def __init__(self, max_level=None, 
                 divisible_dim=[1,2], seed=None, 
                 cut_at_midpoint=False, 
                 cut_at_largest_contrast=True, 
                #  can_prune_before_max_level=False, 
                 prune_threshold_scalar=0., 
                 use_osla=True,
                 prior_slab_prob_func=None, 
                 transition_kernel_func=None, 
                 learned_params=None, 
                 noise_level=-1):
        """
        noise_level: if >=0, use this noise level as sigma for all nodes (no MAD).
                     if <0, use MAD-based node-specific sigma estimation.
        """
        self.learned_params = learned_params
        self.use_osla = use_osla
        for dim in divisible_dim:  # should divisible dim be just based on the image?
            if dim not in [1,2]:
                raise ValueError("divisible_dim must contain only 1 or 2.")
        self.divisible_dim = divisible_dim
        self.max_level = max_level
        self.seed = seed
        self.cut_at_midpoint = cut_at_midpoint
        self.cut_at_largest_contrast = cut_at_largest_contrast
        self.can_prune_before_max_level = (prune_threshold_scalar > 0.)
        self.prune_threshold_scalar = prune_threshold_scalar
        self.noise_level = noise_level
        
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

        default_val = 0. # XX should be 0.? or 0.1 for numerical stability?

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

    def create_data_dependent_partitions(self, image, image_noiseless=None, get_MSE_at_all_levels=False):
        # print('start of create_data_dependent_partitions')

        # if image.ndim == 3:
        #     image = image.mean(axis=2)
        self.image_original = image
        self.mean_pixel_value = np.mean(image)
        self.image = (image - self.mean_pixel_value)
        self.image_scale = np.std(self.image)
        self.image = self.image / self.image_scale # XX to avoid numerical errors, could be better
        
        self.X_dim = np.ndim(image)
        self.n_rows, self.n_cols = image.shape
        self.n = self.n_rows * self.n_cols
        if self.max_level is None:
            self.max_level = int(math.log2(self.n_rows) + math.log2(self.n_cols)) if self.cut_at_midpoint else int(self.n_rows + self.n_cols - 2)
        
        self.fit_times = np.zeros(self.max_level+1)  # fit time up to level
        self.train_MSEs = np.zeros(self.max_level+1)
        self.test_MSEs = np.zeros(self.max_level+1)
        self.train_MAEs = np.zeros(self.max_level+1)
        self.test_MAEs = np.zeros(self.max_level+1)
            
        self.partitions = {level: [] for level in range(self.max_level + 1)}
        root_node = ((0, self.n_rows), (0, self.n_cols))
        self.partitions[0].append(root_node)
        self.tree_depth = 0        
        self.states_sas = {root_node: 1}  # each node will have a state: either 0 (spike) or 1 (slab)
        self.states_prune = {root_node: 0}  # each node will have a state: either 0 (no prune) or 1 (prune)
        self.logPhi = {}  # produces a dramatic speed increase
        self.split_dim = {}
        self.split_point = {}

        # Compute sigma for root node
        self.node_sigma = {}
        self.node_sigma[root_node] = self.compute_node_sigma(root_node)
        self.estimated_sigma = np.max([self.compute_node_sigma(root_node), 0.0]) # XX to stabilize w_d(A)
        print('noise standard deviation estimated to be ', self.estimated_sigma)

        # print('Mean pixel value:', self.mean_pixel_value)
        
        if self.seed is not None:
            np.random.seed(self.seed)
        max_level_with_nodes = 0
        for previous_level in range(self.max_level+1):
            level = previous_level + 1
            # previous_level = level - 1
            # print('level', previous_level, '---------------------------------------')
            start = time.time()
            for node in self.partitions[previous_level]:
                # print(node, '----------------')
                max_level_with_nodes = previous_level  # XX maybe redundant
                # node_state = self.states_sas[node]
                node_prune_state = self.states_prune[node]
                # If prune or atom, no split
                if node_prune_state == 1 or self.is_atom(node) or previous_level == self.max_level:
                    self.states_prune.update({node: 1})
                    continue

                children = self.fit_children_v2(node)  # should never be None
                self.partitions[level].extend(children)  # not in fit_children_v2 because it needs level

                max_level_with_nodes = level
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
                        d = self.split_dim.get(node)
                        prob_slab = self.posterior_slab_probability(child, d)
                        child_state = bernoulli.rvs(prob_slab, size=1)[0]
                        self.states_sas.update({child: child_state})

                    # Compute child's noise standard deviation (internal node or leaf)
                    self.node_sigma[child] = self.compute_node_sigma(child)
            end = time.time()
            self.fit_times[previous_level] = end - start
            if get_MSE_at_all_levels:
                recon_img = self.reconstruct_image(previous_level)
                diff_img = recon_img - image
                self.train_MSEs[previous_level] = np.mean(diff_img**2)
                self.train_MAEs[previous_level] = np.mean(np.abs(diff_img))
                if image_noiseless is not None:
                    diff_img = recon_img - image_noiseless
                    self.test_MSEs[previous_level] = np.mean(diff_img**2)
                    self.test_MAEs[previous_level] = np.mean(np.abs(diff_img))
        self.tree_depth = max_level_with_nodes
        return self.partitions

    # def fit_children(self, node, direction, split_point=None):
    #     (row_start, row_end), (col_start, col_end) = node
    #     if direction == 1:
    #         if row_end - row_start < 2:
    #             return None
    #         if split_point is None:
    #             if self.cut_at_largest_contrast:
    #                 val, lc = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=0)
    #             else:
    #                 val = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=0)
    #             split_point = row_start + val
    #         child1 = ((row_start, split_point), (col_start, col_end))
    #         child2 = ((split_point, row_end), (col_start, col_end))
    #         return (child1, child2)
    #     elif direction == 2:
    #         if col_end - col_start < 2:
    #             return None
    #         if split_point is None:
    #             if self.cut_at_largest_contrast:
    #                 val, lc = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=1)
    #             else:
    #                 val = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=1)
    #             split_point = col_start + val
    #         child1 = ((row_start, row_end), (col_start, split_point))
    #         child2 = ((row_start, row_end), (split_point, col_end))
    #         return (child1, child2)
    #     else:
    #         raise ValueError("Invalid direction. Use 1 for vertical or 2 for horizontal.")

    def create_children(self, node, d, loc=None): # XX need to implement Bayesian location
        """
        Does not update self.split_dim or self.split_point.
        """
        if self.is_atom(node):
            raise ValueError("Node is an atom and hence cannot be split.")
        (row_start, row_end), (col_start, col_end) = node
            
        if self.cut_at_largest_contrast:  # greedy splitting
            if d == 1:
                if row_end - row_start < 2:
                    return None
                val, lc = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=0)
                split_point = row_start + val
                child1 = ((row_start, split_point), (col_start, col_end))
                child2 = ((split_point, row_end), (col_start, col_end))
                return (child1, child2)
            elif d == 2:
                if col_end - col_start < 2:
                    return None
                val, lc = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=1)
                split_point = col_start + val
                child1 = ((row_start, row_end), (col_start, split_point))
                child2 = ((row_start, row_end), (split_point, col_end))
                return (child1, child2)
            else:
                raise ValueError("Invalid direction. Use 1 for vertical or 2 for horizontal.")

        if d == 1:
            val = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=0)
            split_point = row_start + val
            child1 = ((row_start, split_point), (col_start, col_end))
            child2 = ((split_point, row_end), (col_start, col_end))
            return (child1, child2)
        elif d == 2:
            val = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=1)
            split_point = col_start + val
            child1 = ((row_start, row_end), (col_start, split_point))
            child2 = ((row_start, row_end), (split_point, col_end))
            return (child1, child2)
        else:
            raise ValueError("Invalid direction. Use 1 for vertical or 2 for horizontal.")


    def fit_children_v2(self, node, to_retrieve=False, return_detail=False):
        if self.is_atom(node):
            raise ValueError("Node is an atom and hence cannot be split.")
        (row_start, row_end), (col_start, col_end) = node
        if to_retrieve:
            d = self.split_dim.get(node)
            split_point = self.split_point.get(node)
            # print(node, 'd, d, split_point, split_point)
            if d == 1:
                child1 = ((row_start, split_point), (col_start, col_end))
                child2 = ((split_point, row_end), (col_start, col_end))
            elif d == 2:
                child1 = ((row_start, row_end), (col_start, split_point))
                child2 = ((row_start, row_end), (split_point, col_end))
            return (child1, child2)
            
        if self.cut_at_largest_contrast:  # greedy splitting
            if col_end - col_start < 2:
                d = 1
                optimal_split_1, lc_1 = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=0)
                if return_detail:
                    return lc_1
                split_point = row_start + optimal_split_1
                child1 = ((row_start, split_point), (col_start, col_end))
                child2 = ((split_point, row_end), (col_start, col_end))
            elif row_end - row_start < 2:
                d = 2
                optimal_split_2, lc_2 = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=1)
                if return_detail:
                    return lc_2
                split_point = col_start + optimal_split_2
                child1 = ((row_start, row_end), (col_start, split_point))
                child2 = ((row_start, row_end), (split_point, col_end))
            else:
                optimal_split_1, lc_1 = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=0)
                optimal_split_2, lc_2 = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=1)
                if np.abs(lc_1) > np.abs(lc_2):
                    if return_detail:
                        return lc_1
                    d = 1
                    split_point = row_start + optimal_split_1
                    child1 = ((row_start, split_point), (col_start, col_end))
                    child2 = ((split_point, row_end), (col_start, col_end))
                else:
                    if return_detail:
                        return lc_2
                    d = 2
                    split_point = col_start + optimal_split_2
                    child1 = ((row_start, row_end), (col_start, split_point))
                    child2 = ((row_start, row_end), (split_point, col_end))
            self.split_dim.update({node: d})
            self.split_point.update({node: split_point})
            return (child1, child2)
        
        # Now does Bayesian splitting. First pick dimension, then pick location.
        if row_end - row_start < 2:
            d = 2
        elif col_end - col_start < 2:
            d = 1
        else:  # can split in either dimension
            lambda_tilde_vec = self.posterior_split_probability_no_s(node)
            sum_lambda_tilde_vec = np.sum(lambda_tilde_vec)
            if sum_lambda_tilde_vec == 0: 
                raise ValueError(f"Cannot split partition {node}. sum(lambda_tilde_vec) is zero.")
            else:
                if len(lambda_tilde_vec) <= 1: 
                    print("len(lambda_tilde_vec) <= 1")
                # Probability of splitting in dimension 1
                lambda_tilde_vec = lambda_tilde_vec / sum_lambda_tilde_vec  # XX use numerically stable normalization
                prob_split_in_dim1 = lambda_tilde_vec[0] if len(lambda_tilde_vec) > 1 else 0.5
            try:
                d = bernoulli.rvs(1.-prob_split_in_dim1, size=1)[0] + 1
            except ValueError:
                print(ValueError)
                d = 1 if prob_split_in_dim1 > 0.5 else 2

        # XX pick location

        if d == 1:
            val = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=0)
            split_point = row_start + val
            child1 = ((row_start, split_point), (col_start, col_end))
            child2 = ((split_point, row_end), (col_start, col_end))
            self.split_dim.update({node: d})
            self.split_point.update({node: split_point})
            return (child1, child2)
        elif d == 2:
            val = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=1)
            split_point = col_start + val
            child1 = ((row_start, row_end), (col_start, split_point))
            child2 = ((row_start, row_end), (split_point, col_end))
            self.split_dim.update({node: d})
            self.split_point.update({node: split_point})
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
            if depth > self.tree_depth:
                return
            indent = "    " * depth
            sigma_val = self.node_sigma.get(node, None)
            print(f"{indent}Level {depth}: {node}, sigma: {sigma_val}")
            if depth < self.tree_depth and not self.is_atom(node) and self.states_prune[node] == 0:
                # children = self.fit_children(node, 1) or self.fit_children(node, 2)
                # print(depth, depth, self.max_level, self.max_level, elf.tree_depth', self.tree_depth)
                children = self.fit_children_v2(node, to_retrieve=True)
                if children:
                    for child in children:
                        recurse_print(child, depth + 1)

        for root in self.partitions[0]:
            recurse_print(root, depth=0)

    def generate_color(self, number):
        # Ensure the number is positive
        number = abs(number)
        
        # Generate RGB values from the number by using modulo operations
        r = (number * 12345) % 256
        g = (number * 67890) % 256
        b = (number * 112233) % 256
        
        return (r/255, g/255, b/255)  # Normalize to the [0, 1] range for matplotlib

    def visualize_partitions(self, level_to_visualize):
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(self.image, cmap='gray', vmin=np.min(self.image), vmax=np.max(self.image))
        for level in range(level_to_visualize + 1):
            if not self.partitions.get(level, []):
                continue
            line_width = 1. * (2. - level / self.tree_depth)
            # edge_color = self.generate_color(level)
            for node in self.partitions[level]:
                (row_start, row_end), (col_start, col_end) = node
                # is_spike = self.states_sas[node] == 0
                # edge_color = 'green' if is_spike else 'red'
                edge_color = 'red'
                rect = patches.Rectangle(
                    (col_start - 0.5, row_start - 0.5),
                    col_end - col_start,
                    row_end - row_start,
                    linewidth=line_width, edgecolor=edge_color, facecolor='none'
                    )
                ax.add_patch(rect)

        plt.title(f'Image with Partitions up to Level {level_to_visualize}')
        plt.axis('off')
        plt.show()

    def visualize_partitions_ax(self, ax):
        ax.imshow(self.image, cmap=gray, vmin=np.min(self.image), vmax=np.max(self.image))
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

    def is_atom(self, node):
        return self.get_area(node) < 1.0000000001
    
    def get_area(self, node):
        (row_start, row_end), (col_start, col_end) = node
        node_height = row_end - row_start
        node_width  = col_end - col_start
        return node_height * node_width
    
    def get_level_scaled(self, node):
        """
        If using BH, this returns the nodes level in the tree.
        If splitting away from midpoint UH, this allows priors to depend on node size rather than level in the tree.
        """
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

        if self.cut_at_midpoint or (length==2 and not self.cut_at_largest_contrast):
        # if (self.cut_at_midpoint or length==2) and not self.cut_at_largest_contrast:
            return length // 2

        # Find the split point that minimizes the absolute value of detail coefficient
        detail_vector = self.calculate_detail_vector(region, axis)

        if self.cut_at_largest_contrast:
            optimal_split = np.argmax(np.abs(detail_vector)) + 1  # Add 1 because we exclude the 0-th index
            return optimal_split, detail_vector[optimal_split-1]
        
        # print('calculate_adaptive_split: probability according to contrast')
        prob_vec = self._normalize_prob(np.abs(detail_vector)**1, arg_is_log=False, to_log=False)
        split_location = np.random.choice(np.arange(len(detail_vector)), p=prob_vec) + 1
        return split_location, detail_vector[split_location - 1]
    
    def _normalize_prob(self, log_prob, arg_is_log=True, to_log=False):
        if not arg_is_log:
            if np.sum(log_prob) == 0.:
                print('_normalize_prob: returning', np.shape(log_prob), 'of zeros')
                return log_prob
            log_prob = np.ma.log(log_prob).filled(-np.inf)
        max_log_prob = np.max(log_prob)
        if max_log_prob == -np.inf:
            return np.exp(log_prob)
        log_prob_scaled = log_prob - max_log_prob
        prob = np.exp(log_prob_scaled)
        prob /= np.sum(prob)
        if to_log:
            return np.ma.log(prob).filled(-np.inf)
        return prob 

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
        
        # return p_prior / (p_prior + (1 - p_prior) * np.exp(log_M_vec[0] - log_M_vec[1]))
        # print(log_M_d_s, psp)  # [-120952.2094594962, -1200.391990693781] 0.961214876067338
        # M_d_s_A = psp * np.exp(log_M_d_s[1]) + (1.-psp) * np.exp(log_M_d_s[0]) # XX can make more stable
        # if M_d_s_A == 0:  # XX rounding error workaround, fix this
        #     val = np.max([np.log(psp) + log_M_d_s[1], np.log(1.-psp) + log_M_d_s[0]])
        #     return val if to_log else np.exp(val)
        # return np.log(M_d_s_A) if to_log else M_d_s_A

    # def map_M(self, node, d, s, to_log=False): # XX change name to map_M_d_s
    #     w_d_A = self.map_w(node, d)
    #     sigma_epsilon = self.node_sigma.get(node, 1.0)
    #     # sigma_epsilon = 0.1
    #     mean = 0
    #     std = sigma_epsilon * np.sqrt(1 + s * self.map_tau(node))
    #     log_M_d_s_A = norm.logpdf(w_d_A, loc=mean, scale=std)
    #     if node == ((0, self.n_rows), (0, self.n_cols)):
    #         print(node, 'd', d, 's', s)
    #         print('w_d_A', w_d_A)
    #         print('sigma_epsilon', sigma_epsilon)
    #         print('log_M_d_s_A', log_M_d_s_A)
    #     return log_M_d_s_A if to_log else np.exp(log_M_d_s_A)
    
    # def map_Phi_no_s(self, node, to_log=False):  # XX change name to map_Phi
    #     """
    #     Recursively computes the map_Phi value for a given node.
    #     """
    #     # print('in map_Phi_no_s()', node)
    #     if self.is_atom(node):
    #         return 0. if to_log else 1.  # Terminal node condition
    #     if node in self.logPhi:
    #         return self.logPhi[node] if to_log else np.exp(self.logPhi[node])
    #     ppp = self.prior_prune_probability(node, 0)
    #     weighted_sum = ppp * self.marginal_likelihood_wavelet_coefficients(node) 
    #     if ppp < 1:  # to avoid unnecessarily calling map_convenient_product_vector
    #         log_tk = np.log(1.-ppp)  # negative
    #         log_curr = self.map_convenient_product_vector_no_s(node, to_log=True) 
    #         max_log_curr = np.max(log_curr)
    #         try:
    #             weighted_sum += np.exp(log_tk + log_curr[0])
    #             weighted_sum += np.exp(log_tk + log_curr[1])
    #         except RuntimeWarning:
    #             print('ppp', ppp)
    #             print('self.marginal_likelihood_wavelet_coefficients(node) ', self.marginal_likelihood_wavelet_coefficients(node) )
    #             print('log_curr', log_curr)
    #         # weighted_sum += np.exp(log_tk + log_curr[0])
    #         # weighted_sum += np.exp(log_tk + log_curr[1])
    #     log_Phi = np.log(weighted_sum)
    #     self.logPhi.update({node: log_Phi})
    #     return log_Phi if to_log else weighted_sum
    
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
            log_Phi = self.marginal_likelihood_wavelet_coefficients(node, to_log=True) 
            self.logPhi.update({node: log_Phi})
            return log_Phi if to_log else np.exp(log_Phi)
        if self.use_osla:
            log_Phi = self.marginal_likelihood_wavelet_coefficients(node, to_log=True) 
            self.logPhi.update({node: log_Phi})
            return log_Phi if to_log else np.exp(log_Phi)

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
        # print('map_convenient_product_vector_no_s', node)
        if node in self.states_prune and self.states_prune[node] == 1:
            print('self.states_prune[node] == 1 inside map_convenient_product_vector_no_s()')
        convenient_product_vector = []
        default_val = -np.inf if to_log else 0.0
        pspv = self.prior_split_probability_vec(node) 
        for d in self.divisible_dim:  # XX need to add locations for Bayesian
            # lambda_d = self.prior_split_probability(node, d)
            lambda_d = pspv[d-1]
            if lambda_d == 0:
                convenient_product_vector.append(default_val)
                continue

            # children = self.fit_children(node, d)
            children = self.create_children(node, d)  # XX need to change this for Bayesian (this function should never be called in greedy splitting)
            if children is None:
                print('inside if children is None')
                convenient_product_vector.append(default_val)
                continue
            left_child, right_child = children
            log_phi_left = self.map_Phi_no_s(left_child, to_log=True)
            log_phi_right = self.map_Phi_no_s(right_child, to_log=True)

            log_M_d = self.map_M_d(node, d, to_log=True)

            val = np.log(lambda_d) + log_M_d + log_phi_left + log_phi_right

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
        # print('posterior_split_probability_no_s', node)
        log_conv_prod_vect = self.map_convenient_product_vector_no_s(node, to_log=True)
        if np.all(log_conv_prod_vect == -np.inf):
            print('log_conv_prod_vect is all -inf')
            if len(log_conv_prod_vect) == 2:
                return [0., 0.]
            elif len(log_conv_prod_vect) == 1:
                print('log_conv_prod_vect is length 1')
                return [0.]
        
        max_log = np.max(log_conv_prod_vect)
        difference = log_conv_prod_vect - max_log
        w = np.exp(difference)  # XX np.exp(-750) rounds to 0
        w = w / np.sum(w)
        return w.tolist()
    
    def prior_prune_probability(self, node, parent_state, to_log=False): 
        if not self.can_prune_before_max_level:
            return -np.inf if to_log else 0.
        if parent_state == 1 or self.is_atom(node):
            return 0. if to_log else 1.
        
        # val = 1. - 1. / 1.01 ** (self.get_level_scaled(node) + 0.0001)
        val = 0.05   # 2020 Li Ma: "η(A)=η0 for all A"
        return np.log(val) if to_log else val
    
    def posterior_prune_probability(self, node, parent_state, to_log=False): 
        
        log_prior_prune_prob = self.prior_prune_probability(node, parent_state, to_log=True)
        if log_prior_prune_prob == -np.inf:
            return -np.inf if to_log else 0.
        
        if parent_state == 1 or self.is_atom(node) or log_prior_prune_prob == 0.:
            return 0. if to_log else 1.
        
        (row_start, row_end), (col_start, col_end) = node
        # node_var = np.var(self.image[row_start:row_end, col_start:col_end])
        node_sd = np.std(self.image[row_start:row_end, col_start:col_end])
        is_node_homogeneous = False # (node_sd == 0.)
        if is_node_homogeneous:
            return 0. if to_log else 1.
        thresh = np.sqrt(2. * np.log(self.n)) * self.estimated_sigma  # threshold for wavelet coeff
        if self.cut_at_largest_contrast:
            max_abs_w = np.abs(self.fit_children_v2(node, to_retrieve=False, return_detail=True))
        else:  # Need to impelement for Bayesian location
            max_abs_w = np.max([np.abs(self.map_w(node, d)) for d in self.divisible_dim])
        # is_node_almost_homogeneous = False
        is_node_almost_homogeneous = (max_abs_w < thresh * self.prune_threshold_scalar)
        # is_node_almost_homogeneous = (node_sd < .2)
        if is_node_almost_homogeneous:
            # print('pruning at node', node, 'max_abs_w', max_abs_w, 'thresh', thresh)
            return 0. if to_log else 1.
        else:
            return -np.inf if to_log else 0.
        
        log_Phi = self.map_Phi_no_s(node, to_log=True)
        log_post_prune_prob = log_prior_prune_prob
        log_post_prune_prob += self.marginal_likelihood_wavelet_coefficients(node, to_log=True)
        log_post_prune_prob -= log_Phi
        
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

    # def reconstruct_image(self):
    #     print('begin image reconstruction =============')
    #     reconstructed_img = np.zeros_like(self.image, dtype=float)#  + self.mean_pixel_value

    #     for level in range(self.tree_depth+1):
    #         print('level', level, '----------')
    #         for node in self.partitions[level]:
    #             print(node)
    #             if self.is_atom(node):
    #                 continue
    #             (row_start, row_end), (col_start, col_end) = node
    #             node_height = row_end - row_start
    #             node_width  = col_end - col_start
    #             area = node_height * node_width
    #             for d in self.divisible_dim:
    #                 if (d == 1 and node_height < 2) or (d == 2 and node_width < 2):  # if the node cannot be split in direction d
    #                     continue
    #                 children = self.fit_children_v2(node, to_retrieve=False)
    #                 if children is None:  # if the node cannot be split in direction d
    #                     continue
    #                 left_child, right_child = children
    #                 if level == self.tree_depth or left_child not in self.partitions[level + 1]:  # if the tree does not split in direction d
    #                     continue
    #                 left_area = self.get_area(left_child)
    #                 right_area = self.get_area(right_child)
    #                 w_d_A = self.map_w(node, d)
    #                 if w_d_A == 0.: # or self.states_sas[node]==0:
    #                     continue
    #                 w_d_A_scaled_left =  w_d_A / np.sqrt(area * left_area / right_area) 
    #                 w_d_A_scaled_right = w_d_A / np.sqrt(area * right_area / left_area) 
    #                 print(w_d_A_scaled_left, w_d_A_scaled_right)
    #                 if self.cut_at_largest_contrast:
    #                     midpoint, lc = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=d-1)
    #                 else:
    #                     midpoint = self.calculate_adaptive_split(self.image[row_start:row_end, col_start:col_end], axis=d-1)

    #                 if d == 1:
    #                     split_point = row_start + midpoint
    #                     reconstructed_img[row_start:split_point, col_start:col_end] += w_d_A_scaled_left
    #                     reconstructed_img[split_point:row_end, col_start:col_end] -= w_d_A_scaled_right

    #                 elif d == 2:
    #                     split_point = col_start + midpoint
    #                     reconstructed_img[row_start:row_end, col_start:split_point] += w_d_A_scaled_left
    #                     reconstructed_img[row_start:row_end, split_point:col_end] -= w_d_A_scaled_right

    #     reconstructed_img *= self.image_scale
    #     reconstructed_img += self.mean_pixel_value
    #     return reconstructed_img


    def reconstruct_image(self, level_to_reconstruct_from=None):
        reconstructed_img = np.zeros_like(self.image, dtype=float)
        if level_to_reconstruct_from is None:
            level_to_reconstruct_from = self.max_level

        for level in range(level_to_reconstruct_from+1):
            for node in self.partitions[level]:
                if self.is_atom(node):
                    continue
                (row_start, row_end), (col_start, col_end) = node
                if node not in self.split_dim:
                    continue

                node_height = row_end - row_start
                node_width  = col_end - col_start
                area = node_height * node_width
                
                d = self.split_dim[node]
                split_point = self.split_point[node]
                children = self.fit_children_v2(node, to_retrieve=True)
                left_child, right_child = children

                left_area = self.get_area(left_child)
                right_area = self.get_area(right_child)
                w_d_A = self.map_w(node, d)
                if w_d_A == 0.:  # or self.states_sas[node]==0:
                    print('w_d_A is zero')
                    continue
                w_d_A_scaled_left =  w_d_A / np.sqrt(area * left_area / right_area) 
                w_d_A_scaled_right = w_d_A / np.sqrt(area * right_area / left_area) 

                if d == 1:
                    reconstructed_img[row_start:split_point, col_start:col_end] += w_d_A_scaled_left
                    reconstructed_img[split_point:row_end, col_start:col_end] -= w_d_A_scaled_right

                elif d == 2:
                    reconstructed_img[row_start:row_end, col_start:split_point] += w_d_A_scaled_left
                    reconstructed_img[row_start:row_end, split_point:col_end] -= w_d_A_scaled_right
                
        reconstructed_img *= self.image_scale
        reconstructed_img += self.mean_pixel_value
        return reconstructed_img

    def fit(self, image):
        self.create_data_dependent_partitions(image)
        # return self.reconstruct_image()
        return
    
    def predict(self, image=None):
        if image is not None:
            self.fit(image)
        return self.reconstruct_image()
    
    def fit_and_predict(self, image, image_noiseless=None):
        self.create_data_dependent_partitions(image, image_noiseless)
        recon_img = self.reconstruct_image()
        return recon_img
    
    def get_string_of_hyperparams(self):
        """Return string of hyperparameters."""
        to_ret = '\tcut_at_largest_contrast ' + str(self.cut_at_largest_contrast) 
        to_ret += '\n\tcut_at_midpoint ' + str(self.cut_at_midpoint) 
        to_ret += '\n\tuse_osla ' + str(self.use_osla) 
        to_ret += '\n\tmax_level ' + str(self.max_level) 
        to_ret += '\n\tprune_threshold_scalar ' + str(self.prune_threshold_scalar)
        return to_ret
        
    @staticmethod
    def _shift(img, dr: int, dc: int):
        "Cyclically shift 2‑D image by (dr, dc)."
        return np.roll(np.roll(img, dr, axis=0), dc, axis=1)

    @classmethod
    def cycle_spinning_denoise(
        cls,
        noisy_img: np.ndarray,
        shifts: list[tuple[int, int]] | None = None,
        **tree_kwargs,
    ) -> np.ndarray:
        """
        Average denoised images over the cyclic shifts in *shifts*.

        Parameters
        ----------
        noisy_img : ndarray  (H×W)
        shifts    : list of (Δrow, Δcol) integers.  
                    Default = eight quarter‑pixel shifts plus (0,0).
        tree_kwargs : hyper‑parameters forwarded to ImagePartitionerUH(...)
        """
        if shifts is None:
            shifts = [(0, 0), (0, 1), (1, 0), (1, 1),
                      (0, -1), (-1, 0), (-1, -1), (1, -1), (-1, 1)]

        acc = np.zeros_like(noisy_img, float)
        for dr, dc in shifts:
            img_s = cls._shift(noisy_img, dr, dc)
            tree  = cls(**tree_kwargs)
            tree.fit(img_s)
            rec_s = tree.reconstruct_image()
            acc  += cls._shift(rec_s, -dr, -dc)

        return acc / len(shifts)
    # cut_at_largest_contrast=True,
    # cut_at_midpoint=False,
    # use_osla=False,
    # max_level=15,
    # can_prune_before_max_level=True
