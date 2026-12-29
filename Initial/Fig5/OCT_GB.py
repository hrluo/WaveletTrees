from IPUH import *
from GBRI import *

import os
from skimage import io, img_as_ubyte

def scale01(img, a=None, b=None):
    if a is None:
        a = img.min()
    if b is None:
        b = img.max()
    return (img - a) / (b - a + 1e-12)

taskID = 1  # int(os.environ['SLURM_ARRAY_TASK_ID'])  # should be 0-39
img_num = (taskID % 10) + (taskID // 100) * 10
print('img_num:', img_num)
uint8_max = 255.

prune_vec = [3.0, 2.2, 1.4, 1.0, 0.6, 0.2]
pts = prune_vec[(taskID // 10) % 10]
n_est = 2  # toggle to 500 for full run
lr = 0.05

print('prune:', pts, '----')

sample_image = io.imread(f'OCT_rect/{img_num}/1.png')
original_image = io.imread(f'OCT_rect/{img_num}/average.png')

sample_image_min = sample_image.min()
sample_image_max = sample_image.max()
sample_image_01 = scale01(sample_image, sample_image_min, sample_image_max)
original_image_01 = scale01(original_image, sample_image_min, sample_image_max)

wk_lrnr = ImagePartitionerUH(
    cut_at_largest_contrast=True,
    cut_at_midpoint=False,
    use_osla=False,
    max_level=2,
    prune_threshold_scalar=pts
)

gbr = GradientBoostingRegressorImage(
    n_estimators=n_est,
    learning_rate=lr,
    weak_learner=wk_lrnr,
    n_iterations=1
)
gbr.fit(sample_image_01)
gbr_recon_img = gbr.get_reconstruction()
gbr_fn = f'res_rect/gbr_early{pts}_{img_num}.png'
io.imsave(gbr_fn, img_as_ubyte(gbr_recon_img / uint8_max))
mse = np.mean((gbr_recon_img - original_image_01)**2)
print(f"mse_gbr: {mse}")
with open(f'res_rect/gbr_early{pts}_mse_{img_num}.txt', 'w') as file:
    file.write(str(mse))

wk_lrnr.create_data_dependent_partitions(sample_image_01)
tree_recon_img = wk_lrnr.reconstruct_image()
tree_fn = f'res_rect/tree_early{pts}_{img_num}.png'
io.imsave(tree_fn, img_as_ubyte(tree_recon_img / uint8_max))
mse = np.mean((tree_recon_img - original_image_01)**2)
print(f"mse_gbr: {mse}")
with open(f'res_rect/tree_early{pts}_mse_{img_num}.txt', 'w') as file:
    file.write(str(mse))
