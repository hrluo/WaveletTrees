from IPUHsoft import *
from GBRI import *

import numpy as np
import os
from skimage import io, color, transform, img_as_ubyte
from skimage.transform import resize
import matplotlib.pyplot as plt

taskID = 0  # an integer in 0-1199
uint8_max = 255.

img_dir = 'train_noisy_independent/'  # 'train_noisy/' or 'aa/'
fn = os.listdir(img_dir)[taskID].split(".jpg")[0]  # '78019_0.2.png'
img_num_noise_c = fn.split(".png")[0]  # '78019_0.2'
sample_image = io.imread(img_dir + fn)

out_dir = "res_singletree"
if not os.path.isdir(out_dir):
    print(f"Directory '{out_dir}' does not exist. Creating it...")
    os.makedirs(out_dir)  # os.makedirs creates parent directories if they don't exist

print(f'img_num_noise_c: {img_num_noise_c} =======================')
for pts in [0.]:
    print('pts:', pts, '----')
    for soft in [1.]:
        print('soft:', soft, '----')
        if soft <= pts:
            print('skipping')
            continue

        partitioner = ImagePartitionerUH(
            cut_at_largest_contrast=True,
            cut_at_midpoint=False,
            use_osla=False,
            max_level=None,
            node_threshold_scalar=soft, 
            prune_threshold_scalar=pts  #pts
        )

        partitions = partitioner.create_data_dependent_partitions(sample_image)

        recon_img = partitioner.reconstruct_image()
        st_fn = f'{out_dir}/st_pts{pts}_soft{soft}_{img_num_noise_c}.png'
        io.imsave(st_fn, img_as_ubyte(recon_img / uint8_max))
