# WaveletTrees / UnbalancedHaarWaveletTree

**Content**
This is the code repository for the research publication "Wavelet Tree Ensembles for Triangulable Manifolds" by Hengrui Luo, Akira Horiguchi and Li Ma. 
The manuscript of this paper can be accessed at https://arxiv.org/abs/2601.20254. 

**Content**  
This repository contains research code for **Unbalanced Haar (UH) partition-tree / wavelet-tree models** for image- and tensor-valued data, including:

- **Bayesian UH wavelet trees** with MCMC posterior sampling (`BayesImagePartitionerUH_localeta`)
- **Additive / backfitting ensembles** of UH trees with uncertainty quantification (`BayesImageBackfitter`, `BayesImageBackfitterLinero`)
- **Deterministic UH tree denoising + boosting scripts** used for image experiments (Fig67)
- A **tensor decision tree + gradient boosting** baseline used in the tensor/video experiment (Fig9)

The code is organized by *figure folders* (e.g., `Fig1`, `Fig6_7_8`, `Fig9`) and is primarily intended to be run from the corresponding folder to reproduce the Figures in our article.

- **Reproducible Code**
  - **Fig1**
    - `Fig1/Fig1_Bayes.ipynb`: Bayesian UH wavelet tree on a single image; MAP partition + posterior sampling.
    - `Fig1/Fig1_opt.ipynb`: optimization-focused / alternative run for Fig1.
  - **Fig3 (compare BH vs UH)**
    - `Fig3.ipynb`: train models and save results.
	- `Fig3plot.qmd`: plot results.
  - **Fig5 (OCT)**
	- Scripts for fitting different methods to images in `OCT_rect`:
  	  - `python OCT_GB.py`
      - `python OCT_Gibbs_Laplace.py`
      - `python OCT_Gibbs_SAS.py`
      - `Rscript OCT_BART.R`
      - `Rscript OCT_BMA.R`  (will need to install the WARP package in https://github.com/dcbdan/WARP)
  - **Fig6_7_8 (BSDS)**
    - `Fig6_7_8/Fig6.ipynb`: produces results used in the manuscript’s Figure 6.
    - Scripts for fitting different methods to images in `Fig6_7_8/train_noisy_independent/`:
      - `python BSDS_GB.py`
      - `python BSDS_Gibbs_Laplace.py`
      - `python BSDS_Gibbs_SAS.py`
      - `Rscript BSDS_BART.R`
      - `Rscript BSDS_SHAH.R`
      - `Rscript BSDS_BMA.R`  (will need to install the WARP package in https://github.com/dcbdan/WARP)
    - `Fig8/plot_Fig8.R` to produce Figure 8.
  - **Fig9 (tensor/video)**
    - `Fig9/Fig9.ipynb`: runs multiple tensor methods on a `64×64×64` tensor video:
      1) UH wavelet tree (`BayesImagePartitionerUH_localeta`)  
      2) Additive UH backfitting (`BayesImageBackfitter`)  
      3) Linero-style backfitting variant (`BayesImageBackfitterLinero`)  
      4) Tensor decision trees + boosting (`TensorDecisionTreeRegressor`, `GradientBoostingRegressor`)
  - **Fig4_12_13_14 (manifold regression experiments)**
    - `Fig4_12_13_14/sim_and_models.ipynb`: simulation + NOAA experiments for non-Fréchet-based tree models.
    - `Fig4_12_13_14/Example_sphere.ipynb`: example workflow on spherical / manifold data.
    - `Fig4_12_13_14/*.R`: Fréchet-based tree/forest/boosting models and experiments.
  - **Fig11 (splitting method comparison)**
	- `Fig11/Fig6.ipynb`: produces results used in the manuscript's Figure 11.
	- `Fig11/sim1_Fig11/plot_Fig11.qmd`: creates MSE plots in Figure 11.

- **Dependencies**
  - Python: `numpy`, `scipy`, `matplotlib`, `scikit-image`, `scikit-learn`, `tensorly`
  - R (optional, only for the R scripts): a recent R installation and the packages required by the `.R` files.

---

**General Usage**

***1) (Bayesian) UH wavelet tree for a single image (Fig1)***

```python
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color, img_as_float

# Run from the Fig1 folder, or add Fig1/ to your PYTHONPATH.
from UHtree import *

img = io.imread("astronaut.jpeg")
img = img_as_float(color.rgb2gray(img))
#optimization approach
model = ImagePartitionerUH(cut_at_largest_contrast=True,
                             cut_at_midpoint=False,    #False means UH; True means BH
                             use_osla=False,
                             max_level=None,           # maximum partition depth (None = no explicit cap)
                             prune_threshold_scalar=b) # prune multiplier used with MAD estimate
model.create_data_dependent_partitions()
#Reconstruction 
recon = model.reconstruct_image()

#Bayesian approach
model2 = BayesImagePartitionerUH_localeta(
    img,
    max_level=8,             # maximum partition depth (None = no explicit cap)
    alpha_eta=1.0,           # Beta prior hyperparameters for local prune prob η
    beta_eta=1.0,
    global_noise_level=1e-5, # if None, noise is estimated from the image
    num_mcmc_samples=1000,
    seed=42
)

model2.run_mcmc()
#Reconstruction 
# MAP (default) reconstruction from the best sampled partition:
recon = model.reconstruct_image(use_map=True)

plt.imshow(recon, cmap="gray")
plt.axis("off")
plt.title("UH wavelet tree reconstruction (MAP)")
plt.show()
```

Helpful extras:
- `model.print_tree()` prints the MAP partition tree.
- `model.visualize_partitions()` shows the partition boundaries.
- `model.visualize_map_partition_by_level(level=k)` visualizes partitions at a chosen depth.

---

***2) Additive UH backfitting (Bayesian backfitting) ensemble (Fig1 / Fig9)***

```python
import matplotlib.pyplot as plt
from Backfit import BayesImageBackfitter
from UHtree import BayesImagePartitionerUH_localeta

backfitter = BayesImageBackfitter(
    base_regressor=BayesImagePartitionerUH_localeta,
    image=img,
    num_components=100,    # number of additive components
    max_level=None,        # forwarded to base_regressor
    alpha_eta=1.0,
    beta_eta=10.0,
    global_noise_level=1e-5,
    num_mcmc_samples=100,  # per-component samples (keep small for speed)
    seed=42
)

final_fit = backfitter.fit(num_backfit_iterations=10)

plt.imshow(final_fit, cmap="gray")
plt.axis("off")
plt.title("Backfitting ensemble reconstruction")
plt.show()
```

`BayesImageBackfitter` stores per-iteration posterior draws for each component and can summarize uncertainty via `backfitter.posterior_summary(...)` (mean/std/credible intervals).

---

***3) Deterministic UH tree denoising used by Fig67 scripts***

```python
from IPUHsoft import ImagePartitionerUH

partitioner = ImagePartitionerUH(
    max_level=None,
    cut_at_largest_contrast=True,
    cut_at_midpoint=False,
    use_osla=False,
    node_threshold_scalar=0.01,
    prune_threshold_scalar=0.01
)

partitioner.create_data_dependent_partitions(img)
recon = partitioner.reconstruct_image()
```

---

***4) Tensor decision tree + gradient boosting (Fig9 baseline)***

```python
from TensorDecisionTreeRegressor import TensorDecisionTreeRegressor
from GradientBoosting import GradientBoostingRegressor

# X: (n_samples, d1, d2, ..., dK) tensor inputs
# y: (n_samples,) scalar outputs
tree = TensorDecisionTreeRegressor(
    max_depth=3,
    min_samples_split=2,
    split_method="variance",
    split_rank=3,
    n_mode=4
)

gbr = GradientBoostingRegressor(
    n_estimators=30,
    learning_rate=0.1,
    weak_learner=tree
)

# (optional) fit a single tree first
tree.fit(X_train, y_train)

# then fit the boosting ensemble
gbr.fit(X_train, y_train, X_test, y_test)
y_hat = gbr.predict(X_test)
```

***5) Manifold regression on the sphere (Fig4_12_13_14)***

This folder contains code for **regression on the 2-sphere S²** (a common manifold setting), including:
- **Python (non‑Fréchet) tree/ensemble models** implemented directly inside the notebook `sim_and_models.ipynb`
- **R (Fréchet-based) forest/boosting models** in `sim_frechet.R`, `sim_noaa.R` (plus `RRFB_Sphere.R`, `RRFF_Sphere.R`)
- A small **NOAA anomaly** demo using the provided `manifold_data/*.csv` files

**Python notebook workflow (non‑Fréchet models + baselines)**

1. Change into the folder and open the notebook:
```bash
cd Fig4_12_13_14
jupyter notebook sim_and_models.ipynb
```

2. In the notebook, run the **“Models”** section cells first (this defines classes such as `SpherePartitionerUH`, `SphereBoostRegressor`, random‑rotation ensembles, and optional GP baselines).

3. For each experiment (**“Test fun 1/2/3”**), scroll to the corresponding **“Fit models”** block and flip `if False:` → `if True:` for the model(s) you want to run.

Minimal UH tree usage *inside the notebook* (after the model-definition cells have been executed):
```python
tree = SpherePartitionerUH(max_depth=30, min_points=4, method="adapt", sigma=0.05)
tree.fit(X_train, y_train)
y_hat = tree.predict(X_test)
```

The notebook saves intermediate datasets and predictions to CSV/TXT files in the same directory (e.g., `sim1_*.csv`, `sim2_*.csv`, `*_preds_*.csv`).

**NOAA anomaly demo (Python)**

At the bottom of `sim_and_models.ipynb`, the **“NOAA”** section loads:
- `manifold_data/train_X_anomaly_2023.csv`, `manifold_data/train_y_anomaly_2023.csv`
and performs a train/test split before fitting the selected model(s). You can switch among models the same way (toggle the `if True/False` blocks).

**R scripts workflow (Fréchet-based models)**

From the same directory:
```bash
Rscript sim_frechet.R   # simulation experiment (expects sim3_data_*.csv naming by default)
Rscript sim_noaa.R      # NOAA experiment (expects noaa_X_train_*.csv etc.)
```
 

**Abstract**
We introduce a wavelet-ensemble framework that marries unbalanced Haar (UH) trees with bootstrap and rotation techniques. Each learner grows a recursive partition by maximizing the empirical UH coefficient
computed with respect to the empirical measure on the sample. Because the split location depends on the bootstrap resample (or the rotated coordinates), every tree is different; thus, UH bases can now be bagged or boosted while retaining orthogonality and energy conservation. Then we provide an intrinsic generalization to generic triangulated manifold domains via empirical measures. Experiments on images, synthetic data on spheres, and climate anomalies, show significant gains over existing tree-based wavelet methods and classical forests while providing posterior uncertainty through a Bayesian variant.

**Citation**
We provided both iPynb illustrative code, Python production code for reproducible and experimental purposes under [LICENSE](https://github.com/hrluo/WaveletTrees/blob/master/LICENSE).
Please cite our paper using following BibTeX item:

    @article{luo2026wavelettrees,
		title={Wavelet Tree Ensembles for Triangulable Manifolds}, 
		author={Hengrui Luo and Akira Horiguchi and Li Ma},
		year={2026},
		eprint={2601.20254},
		archivePrefix={arXiv},
		primaryClass={stat.ME},
		url={https://arxiv.org/abs/2601.20254}, 
    }

Thank you again for the interest and please reach out if you have further questions.
