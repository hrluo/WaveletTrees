from BayesUHCartBackfittingRegressor import *

import os
from skimage import io, img_as_ubyte

def scale01(img, a=None, b=None):
    if a is None:
        a = img.min()
    if b is None:
        b = img.max()
    return (img - a) / (b - a + 1e-12)

taskID = 0  # an integer between 0 - 1199

img_dir = 'train_noisy_independent/'
fn = os.listdir(img_dir)[taskID].split(".jpg")[0]  # '78019_0.2.png'                                                                                                                                                                      
img_num_noise_c = fn.split(".png")[0]  # '78019_0.2'                                                                                                                                                                                      
sample_image = io.imread(img_dir + fn)
sample_image_min = sample_image.min()
sample_image_max = sample_image.max()
sample_image_01 = scale01(sample_image, sample_image_min, sample_image_max)

img_num = img_num_noise_c.split("_")[0]
original_image = io.imread(f'train_noiseless/{img_num}.jpg')
original_image_01 = scale01(original_image, sample_image_min, sample_image_max)

print('img_num_noise_c:', img_num_noise_c, '=======================')
ns = 0  # toggle to 1000 for full run

lap_fn = f'res/laplace_{img_num_noise_c}_skip{ns}.png'
print(lap_fn)
if os.path.exists(lap_fn):
    print(f"'{lap_fn}' exists.")
    import sys
    sys.exit(0)  # Exit successfully                                                                                                                                                                       
else:
    print('Continuing execution')

laplace_reg = BayesUHCartBackfittingRegressor(
    image=sample_image_01,
    num_components=2,  # change to 200 for full run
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

laplace_reg.fit(num_backfit_iterations=5, num_skip=0, store_every=1, verbose=True)
# laplace_reg.fit(num_backfit_iterations=500, num_skip=ns, store_every=10, verbose=True)  # toggle on for full run
laplace_recon_img = laplace_reg.predict()

mse = np.mean((laplace_recon_img - original_image_01)**2)
print(f"mse_laplace: {mse}")
with open(f'res/laplace_mse_{img_num_noise_c}_skip{ns}.txt', 'w') as file:
    file.write(str(mse))

laplace_recon_img = np.clip(laplace_recon_img, 0, 1)
io.imsave(f'res/laplace_{img_num_noise_c}_skip{ns}.png', img_as_ubyte(laplace_recon_img))
