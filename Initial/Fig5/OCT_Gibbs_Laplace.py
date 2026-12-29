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

# Example A: Laplace mixture (defaults match the Laplace variant)
laplace_reg = BayesUHCartBackfittingRegressor(
    image=sample_image_01,
    num_components=200,
    likelihood="laplace",
    shrinkage="ridge",         # turn on per-tree shrinkage
    cart_kwargs=dict(
        alpha=0.95, beta=0.5, #beta=2,            # depth prior
        min_pixels_per_leaf=8,
        a_pi=1.0, b_pi=9.0,
        laplace_scale_mult=3,          # b = 3 * MAD sigma
        pi=1.0,                          # mixture weight for Laplace
        balanced=False,                   # allow unbalanced UH splits
        split_loc_hyper = 0.0,  # set to 0 for uniform prior on split locations
        # max_level=10, 
        # mad_multiplier = np.sqrt(1/5)
    ),
)

# laplace_reg.fit(num_backfit_iterations=70, num_skip=30, store_every=10, verbose=True)  # toggle for full run
laplace_reg.fit(num_backfit_iterations=2, num_skip=2, store_every=1, verbose=True)
laplace_recon_img = laplace_reg.predict()
# laplace_recon_img = np.clip(laplace_recon_img, 0, 1)
io.imsave(f'res_rect/laplace_{img_num}.txt', laplace_recon_img)
mse = np.mean((laplace_recon_img - original_image_01)**2)
print(f"mse_laplace: {mse}")
with open(f'res_rect/laplace_mse_{img_num}.txt', 'w') as file:
    file.write(str(mse))

laplace_recon_img = np.clip(laplace_recon_img, 0, 1)
io.imsave(f'res_rect/laplace_{img_num}.png', img_as_ubyte(laplace_recon_img))
