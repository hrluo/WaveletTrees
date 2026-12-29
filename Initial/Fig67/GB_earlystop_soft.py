from IPUHsoft import *
from GBRI import *

import numpy as np
import os
from skimage import io, color, transform, img_as_ubyte
from skimage.transform import resize
import matplotlib.pyplot as plt

taskID = 0  # an integer in 0-1199
uint8_max = 255.

img_dir = 'train_noisy_independent/' 
fn = os.listdir(img_dir)[taskID].split(".jpg")[0]  # '78019_0.2.png'
img_num_noise_c = fn.split(".png")[0]  # '78019_0.2'
sample_image = io.imread(img_dir + fn)

n_est = 2 #500
lr = 0.05

if True:  # Toggle to True if we want early stopping without soft thresholding
    out_dir = "res_GB_early"
    soft_vec = [0.]
if True:  # Toggle to True if we want early stopping with soft thresholding
    out_dir = "res_GB_soft"
    soft_vec = [1.]  # A good default value is 0.1, but 1.0 is faster for testing purposes

if not os.path.isdir(out_dir):
    print(f"Directory '{out_dir}' does not exist. Creating it...")
    os.makedirs(out_dir)  # os.makedirs creates parent directories if they don't exist

print('img_num_noise_c:', img_num_noise_c, '=======================')
for ets in [0.2]:
    print('ets:', ets, '----')
    for soft in soft_vec:
        gbr_fn = f'{out_dir}/gbr_early{ets}_soft{soft}_learn{lr}_{img_num_noise_c}.png'
        print(gbr_fn)
        if os.path.exists(gbr_fn):
            print(f"'{gbr_fn}' exists.")
            continue

        wk_lrnr = ImagePartitionerUH(
            cut_at_largest_contrast=True,
            cut_at_midpoint=False,
            use_osla=False,
            max_level=None,
            node_threshold_scalar=soft, 
            prune_threshold_scalar=ets
        )

        gbr = GradientBoostingRegressorImage(
            n_estimators=n_est,
            learning_rate=lr,
            weak_learner=wk_lrnr,
            n_iterations=1
        )
        gbr.fit(sample_image)
        gbr_recon_img = gbr.get_reconstruction()
        io.imsave(gbr_fn, img_as_ubyte(gbr_recon_img / uint8_max))

