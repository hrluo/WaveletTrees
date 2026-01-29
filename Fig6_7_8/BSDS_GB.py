from IPUHsoft import *
from GBRI import *

import numpy as np
import os
from skimage import io, color, transform, img_as_ubyte
from skimage.transform import resize
import matplotlib.pyplot as plt

def scale01(img, a=None, b=None):
    if a is None:
        a = img.min()
    if b is None:
        b = img.max()
    return (img - a) / (b - a + 1e-12)

taskID = 0  # 0 - 1199

img_dir = 'train_noisy_independent/' # 'aa/' or 'train_noisy/'
fn = os.listdir(img_dir)[taskID].split(".jpg")[0]  # '78019_0.2.png'                                                                                                                                                                      
img_num_noise_c = fn.split(".png")[0]  # '78019_0.2'                                                                                                                                                                                      
sample_image = io.imread(img_dir + fn)
sample_image_min = sample_image.min()
sample_image_max = sample_image.max()
sample_image_01 = scale01(sample_image, sample_image_min, sample_image_max)

img_num = img_num_noise_c.split("_")[0]
original_image = io.imread(f'train_noiseless/{img_num}.jpg')
original_image_01 = scale01(original_image, sample_image_min, sample_image_max)

early_vec = [0.15]
soft_vec = [0.2]

n_est = 2  # toggle to 500 for full run
lr = 0.05

for ets in early_vec:
    for soft in soft_vec:
        gbr_fn = f'res/gbr_early{ets}_soft{soft}_{img_num_noise_c}.png'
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
        gbr.fit(sample_image_01)
        gbr_recon_img = gbr.get_reconstruction()
        
        io.imsave(gbr_fn, img_as_ubyte(gbr_recon_img))
        # io.imsave(gbr_fn, img_as_ubyte(gbr_recon_img / uint8_max))

        mse = np.mean((gbr_recon_img - original_image_01)**2)
        print(f"mse_gbr: {mse}")
        with open(f'res/gbr_mse_early{ets}_soft{soft}_{img_num_noise_c}.txt', 'w') as file:
            file.write(str(mse))
