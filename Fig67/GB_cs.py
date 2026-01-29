from IPUHCS import *
from GBRICS import *

import numpy as np
import os
from skimage import io, color, transform, img_as_ubyte
from skimage.transform import resize
import matplotlib.pyplot as plt

taskID = 0  # an integer in 0-1199
uint8_max = 255.

prune_vec = [0.25]

img_dir = 'train_noisy_independent/'
fn = os.listdir(img_dir)[taskID].split(".jpg")[0]  # '78019_0.2.png'
img_num_noise_c = fn.split(".png")[0]  # '78019_0.2'
sample_image = io.imread(img_dir + fn)

n_est = 2  # 500
lr = 0.05

out_dir = "res_GB_cs"
if not os.path.isdir(out_dir):
    print(f"Directory '{out_dir}' does not exist. Creating it...")
    os.makedirs(out_dir) # os.makedirs creates parent directories if they don't exist
else:
    print(f"Directory '{out_dir}' already exists.")

# choose the same set of 9 quarter‑pixel shifts
cycle_shifts = [(0, 0), (0, 1), (1, 0), (1, 1),
                (0, -1), (-1, 0), (-1, -1), (1, -1), (-1, 1)]

print('img_num_noise_c:', img_num_noise_c, '=======================')
for pts in prune_vec:
    print('prune:', pts, '----')

    wk_params = dict(
        cut_at_largest_contrast=True,
        cut_at_midpoint=False,
        use_osla=False,
        max_level=None,
        prune_threshold_scalar=pts
    )

    
    # === Cycle‑spun boosted model =====================================
    gbr_denoised = GradientBoostingRegressorImage.cycle_spinning_denoise(
        sample_image,
        n_estimators=n_est,
        learning_rate=lr,
        weak_learner_kwargs=wk_params,
        shifts=cycle_shifts
    )
    gbr_denoised = np.clip(gbr_denoised,0.,uint8_max)
    io.imsave(f'{out_dir}/gbrCS_prune{pts}_learn{lr}_{img_num_noise_c}.png',
              img_as_ubyte(gbr_denoised / uint8_max))


    # === Cycle‑spun single‑tree denoising =============================
    tree_denoised = ImagePartitionerUH.cycle_spinning_denoise(
        sample_image, shifts=cycle_shifts, **wk_params
    )
    #print(np.amax(tree_denoised),np.amin(tree_denoised))
    tree_denoised = np.clip(tree_denoised,0.,uint8_max)
    print(np.amax(tree_denoised),np.amin(tree_denoised))
    io.imsave(f'{out_dir}/treeCS_prune{pts}_{img_num_noise_c}.png',
              img_as_ubyte(tree_denoised / uint8_max))
