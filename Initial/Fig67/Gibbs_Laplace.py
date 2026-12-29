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

img_dir = 'train_noisy_independent/' # 'aa/' or 'train_noisy/'
print(os.listdir(img_dir))  
fn = os.listdir(img_dir)[taskID]  # '78019_0.2.png'  
img_num_noise_c = fn.split('.png')[0]  # '78019_0.2' 
sample_image = io.imread(img_dir + fn)
sample_image_min = sample_image.min()
sample_image_max = sample_image.max()
sample_image_01 = scale01(sample_image, sample_image_min, sample_image_max)

out_dir = "res_Gibbs_ind5"
if not os.path.isdir(out_dir):
    print(f"Directory '{out_dir}' does not exist. Creating it...")
    os.makedirs(out_dir) # os.makedirs creates parent directories if they don't exist
else:
    print(f"Directory '{out_dir}' already exists.")

print('img_num_noise_c:', img_num_noise_c, '=======================')

for ns in [2]: # [1000]
    # Example A: Laplace mixture (defaults match the Laplace variant)
    lap_fn = f'{out_dir}/laplace_{img_num_noise_c}_skip{ns}.png'
    print(lap_fn)
    if os.path.exists(lap_fn):
        print(f"'{lap_fn}' exists.")
        continue

    laplace_reg = BayesUHCartBackfittingRegressor(
        image=sample_image_01,
        num_components=2,  # 200
        likelihood="laplace",
        shrinkage="ridge",         # turn on per-tree shrinkage

        cart_kwargs=dict(
            alpha=0.95, beta=0.5, #beta=2,            # depth prior
            min_pixels_per_leaf=4,
            a_pi=1.0, b_pi=9.0,
            laplace_scale_mult=3,          # b = 3 * MAD sigma
            pi=1.0,                          # mixture weight for Laplace
            balanced=False,                   # allow unbalanced UH splits
            split_loc_hyper = 0.0,  # set to 0 for uniform prior on split locations
        ),
    )

    # laplace_reg.fit(num_backfit_iterations=500, num_skip=ns, store_every=10, verbose=True)
    laplace_reg.fit(num_backfit_iterations=2, num_skip=ns, store_every=1, verbose=True)
    laplace_recon_img = laplace_reg.predict()

    laplace_recon_img = np.clip(laplace_recon_img, 0, 1)
    io.imsave(f'{out_dir}/laplace_{img_num_noise_c}_skip{ns}.png', img_as_ubyte(laplace_recon_img))
