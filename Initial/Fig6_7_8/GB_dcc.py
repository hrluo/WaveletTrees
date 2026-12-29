from IPUH import *
from GBRI import *

import numpy as np
import pandas as pd
import os
from skimage import io, color, transform
from skimage.transform import resize
# import matplotlib.pyplot as plt

taskID = int(os.environ['SLURM_ARRAY_TASK_ID'])



def rescale_to_01(img):
    imin = img.min()
    return (img - imin) / (np.max(img) - imin)

def load_image_resize(filepath, side_len=16, fit_to_01=True):
    # Load the image
    if True:  # OCT
        image = io.imread(filepath)
    else:
        image = io.imread(filepath)[:,:,0]
    
    # Convert to grayscale if it's a color image
    if len(image.shape) == 3:
        image = color.rgb2gray(image)
    
    # Resize the image if height and width are provided
    image = transform.resize(image, (side_len, side_len), anti_aliasing=True)
    
    # Normalize the image
    if fit_to_01:
        return rescale_to_01(image)
        # imin = image.min()
        # image = (image - imin) / (image.max() - imin)
    
    return image


noise_c_vec = [0.1, 0.3, 0.5, 0.7] 
prune_vec = [0.2, 0.25, 0.15, 0.1]

img_dir = 'train/'
img_nums = [x.split(".jpg")[0] for x in os.listdir(img_dir)]
img_num = img_nums[taskID]
# print(img_nums)
n_est = 500
lr = 0.05

# for img_num in img_nums:

print('img_num:', img_num, '=======================')
fn = img_dir + str(img_num) + '.jpg'
# fn = '../OCThumans/' + str(img_num+1) + '/1.tif'
noiseless_image = load_image_resize(fn, 256)
img_sd = np.std(noiseless_image)
for pts in prune_vec:
    print('prune:', pts, '----')

    mse_img_vec = []
    mae_img_vec = []
    mse_train_vec = []
    mae_train_vec = []
    mse_test_vec = []
    mae_test_vec = []
    mse_test_min_vec = []
    mae_test_min_vec = []
    fittimes_vec = []

    fn2 = f"results/gbr_prune{pts}_learn{lr}_{img_num}"

    for noise_c in noise_c_vec:
        fn2_noise = fn2 + '_' + str(noise_c) 
        print(fn2_noise)

        gaussian_noise_level = noise_c * img_sd
        print('image gaussian_noise_level', gaussian_noise_level)
        sample_image = noiseless_image + np.random.normal(0, gaussian_noise_level, noiseless_image.shape)
        
        mse_img = np.mean( (sample_image - np.mean(sample_image))**2 )
        mae_img = np.mean( np.abs(sample_image - np.median(sample_image)) )

        wk_lrnr = ImagePartitionerUH(
            cut_at_largest_contrast=True,
            cut_at_midpoint=False,
            use_osla=False,
            max_level=None,
            prune_threshold_scalar=pts
        )

        gbr = GradientBoostingRegressorImage(
            n_estimators=n_est,
            learning_rate=lr,
            weak_learner=wk_lrnr,
            n_iterations=1
        )
        gbr.fit(sample_image, noiseless_image)

        fittimes_vec.append(gbr.fit_times[0][n_est-1])
        # runtime = end - start
        
        mse_img_vec.append(mse_img)
        mae_img_vec.append(mae_img)
        mse_train_vec.append(gbr.train_MSEs[0][n_est-1])
        mae_train_vec.append(gbr.train_MAEs[0][n_est-1])
        mse_test_vec.append(gbr.test_MSEs[0][n_est-1])
        mae_test_vec.append(gbr.test_MAEs[0][n_est-1])
        mse_test_min_vec.append(np.min(gbr.test_MSEs[0]))
        mae_test_min_vec.append(np.min(gbr.test_MAEs[0]))

        recon_img = gbr.get_reconstruction()
        # print(np.min(recon_img), np.percentile(recon_img, 25), np.percentile(recon_img, 50), np.percentile(recon_img, 75), np.max(recon_img))
        # np.save(fn2_noise + '.npy', recon_img)
        np.savetxt(fn2_noise + '.csv', recon_img, delimiter=",")
        # io.imsave(fn2_noise + '.png', (rescale_to_01(recon_img) * 255.).astype(np.uint8))
        

    # Define the data
    gbr_data = {
        # 'method': 'BM3D', 
        'noise_c': noise_c_vec, 
        'fit time (s)': fittimes_vec, 
        'image MSE': mse_img, 
        'training MSE': mse_train_vec, 
        'test MSE': mse_test_vec, 
        'min test MSE': mse_test_min_vec, 
        'image MAE': mae_img, 
        'training MAE': mae_train_vec, 
        'test MAE': mae_test_vec,
        'min test MAE': mae_test_min_vec
    }

    # Create DataFrame
    gbr_df = pd.DataFrame(gbr_data)
    print(gbr_df)

    gbr_df.to_csv(fn2 + '.csv')
