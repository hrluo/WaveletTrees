from BayesUHCartBackfittingRegressor5 import *

import os
from skimage import io, img_as_ubyte

def scale01(img, a=None, b=None):
    if a is None:
        a = img.min()
    if b is None:
        b = img.max()
    return (img - a) / (b - a + 1e-12)

taskID = 0  # an integer in 0-1199

img_dir = 'train_noisy_independent/'  # 'train_noisy/' or 'aa/'
fn = os.listdir(img_dir)[taskID].split(".jpg")[0]  # '78019_0.2.png'                                                                                                                                                                      
img_num_noise_c = fn.split(".png")[0]  # '78019_0.2'                                                                                                                                                                                      
sample_image = io.imread(img_dir + fn)
sample_image_min = sample_image.min()
sample_image_max = sample_image.max()
sample_image_01 = scale01(sample_image, sample_image_min, sample_image_max)

print('img_num_noise_c:', img_num_noise_c, '=======================')
ns = 2  # 1000

out_dir = "res_Gibbs_ind5"
if not os.path.isdir(out_dir):
    print(f"Directory '{out_dir}' does not exist. Creating it...")
    os.makedirs(out_dir) # os.makedirs creates parent directories if they don't exist
else:
    print(f"Directory '{out_dir}' already exists.")

sas_fn = f'{out_dir}/spikeslab_{img_num_noise_c}_skip{ns}.png'

if os.path.exists(sas_fn):
    print(f"'{sas_fn}' exists.")
    import sys
    sys.exit(0)	 # Exit successfully                                                                                                                                                                       
else:
    print('Continuing execution')

# Example B: Spike–slab (match the spike–slab defaults)
spikeslab_reg = BayesUHCartBackfittingRegressor(
    image=sample_image_01,
    num_components=200,
    likelihood="spike_slab",
    shrinkage="ridge",         # turn on per-tree shrinkage
    cart_kwargs=dict(
        alpha=0.95, beta=0.5, #beta=2,
        min_pixels_per_leaf=4,
        a_pi=1.0, b_pi=9.0,
        tau_mult=3,                    # tau = 3 * MAD sigma
        pi=1.0,                         # prior edge prob
        balanced=False,
        split_loc_hyper = 0.0,  # set to 0 for uniform prior on split locations
    ),
)

# spikeslab_reg.fit(num_backfit_iterations=500, num_skip=ns, store_every=10, verbose=True)
spikeslab_reg.fit(num_backfit_iterations=2, num_skip=ns, store_every=1, verbose=True)
spikeslab_recon_img = spikeslab_reg.predict()

spikeslab_recon_img = np.clip(spikeslab_recon_img, 0, 1)
io.imsave(f'{out_dir}/spikeslab_{img_num_noise_c}_skip{ns}.png', img_as_ubyte(spikeslab_recon_img))
