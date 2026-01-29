
# Running models

Our non-Fréchet-based tree models

- sim_and_models.ipynb holds the code for non-Fréchet-based models, as well as code for simulations and NOAA.

Our Fréchet-based tree models

- sim_frechet.R holds the code for training Fréchet-based models on simulations data.
- sim_noaa.R holds the code for training Fréchet-based models on NOAA data.
- RRFB_Sphere.R holds the code for the random-rotation Fréchet boosting model. 
- RRFB_test_case.R holds test code to try out the random-rotation Fréchet boosting model. 
- RRFF_Sphere.R holds the code for the random-rotation Fréchet forest model.

Residual deep GP models

- We use code from https://github.com/KacperWyrwal/residual-deep-gps/blob/main/experiments/run_synthetic.py#L246

# Plotting results

- Raw numerical results for the simulation studies are already contained in directories sim1/res, sim2/res, and sim3/res. 
- To plot MSEs, use file plot_mse_sim3.qmd.

- NOAA results can be obtained by running code in file sim_and_models.ipynb under header `NOAA`.
