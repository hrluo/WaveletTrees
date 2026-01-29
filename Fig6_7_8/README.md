
Use a command below to fit the corresponding model to the image in the directory `train_noisy_independent`:

- `python BSDS_GB.py`
- `python BSDS_Gibbs_Laplace.py`
- `python BSDS_Gibbs_SAS.py`
- `Rscript BSDS_BART.R`
- `Rscript BSDS_SHAH.R`
- `Rscript BSDS_BMA.R`  (will need to install the WARP package in https://github.com/dcbdan/WARP)

 **Figure 6** can be produced using the file `plot_mse_BSDS.qmd`.

To produce the denoised images in **Figure 7**, use image files 293029_0.2.png and 293029_0.4.png (you may want to put these two image files into their own directory) and run:

1. BMA with cycle spinning step=2 (use file `BSDS_BMA.R`) and 
2. Gradient Boosting with `early_vec = [0.15]` and `soft_vec = [0.0]` and `n_est=500` (use file `BSDS_GB.py`).

**Figure 8** can be produced using the file `Fig8/plot_Fig8.R`.