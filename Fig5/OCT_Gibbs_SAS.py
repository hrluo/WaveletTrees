from BayesUHCartBackfittingRegressor import *

import os
from skimage import io, img_as_ubyte

def scale01(img, a=None, b=None):
    if a is None:
        a = img.min()
    if b is None:
        b = img.max()
    return (img - a) / (b - a + 1e-12)

taskID = 1  # int(os.environ['SLURM_ARRAY_TASK_ID'])  # should be 0-39                                                                                                                                                                         
# img_num = (taskID % 10) + (taskID // 100) * 10
img_num = taskID
print('img_num:', img_num)

sample_image = io.imread(f'OCT_rect/{img_num}/1.png')
sample_image_min = sample_image.min()
sample_image_max = sample_image.max()
sample_image_01 = scale01(sample_image, sample_image_min, sample_image_max)

original_image = io.imread(f'OCT_rect/{img_num}/average.png')
original_image_01 = scale01(original_image, sample_image_min, sample_image_max)

# Example B: Spike–slab (match the spike–slab defaults)
spikeslab_reg = BayesUHCartBackfittingRegressor(
    image=sample_image_01,
    num_components=200,
    likelihood="spike_slab",
    shrinkage="ridge",         # turn on per-tree shrinkage
    cart_kwargs=dict(
        alpha=0.95, beta=0.5, #beta=2,
        min_pixels_per_leaf=8,
        a_pi=1.0, b_pi=9.0,
        tau_mult=3,                    # tau = 3 * MAD sigma
        pi=1.0,                         # prior edge prob
        balanced=False,
        split_loc_hyper = 0.0,  # set to 0 for uniform prior on split locations
        # max_level=10,
        #mad_multiplier = np.sqrt(1/5)
    ),
)

# spikeslab_reg.fit(num_backfit_iterations=70, num_skip=30, store_every=10, verbose=True)  # toggle for full run
spikeslab_reg.fit(num_backfit_iterations=2, num_skip=2, store_every=1, verbose=True)
spikeslab_recon_img = spikeslab_reg.predict()
# spikeslab_recon_img = np.clip(spikeslab_recon_img, 0, 1)
io.imsave(f'res_rect/spikeslab_{img_num}.txt', spikeslab_recon_img)
mse = np.mean((spikeslab_recon_img - original_image_01)**2)
print(f"mse_spikeslab: {mse}")
with open(f'res_rect/spikeslab_mse_{img_num}.txt', 'w') as file:
    file.write(str(mse))

spikeslab_recon_img = np.clip(spikeslab_recon_img, 0, 1)
io.imsave(f'res_rect/spikeslab_{img_num}.png', img_as_ubyte(spikeslab_recon_img))
