library(WARP, lib.loc="bld")
library(imager)

mse <- function(x, obs){ mean((obs - x)^2) }
mae <- function(x, obs){ mean(abs(obs - x)) }

LoadImgAndRescale <- function(fn, to_rescale=TRUE) {
    x <- load.image(fn) |> grayscale() |> imager::resize(256, 256)
    x <- x[, , 1, 1]
    minx <- min(x)
    (x - minx) / (max(obs) - minx)
}

MakeAndSaveNoisyImg <- function(img_path) {
    N <- 256
    img <- load.image(img_path) |> grayscale() |> imager::resize(N, N)
    img <- img[, , 1, 1]  # (N, N)
    img_sd <- sd(img)
    
    tmp <- img_path |> stringr::str_split("/train/") |> _[[1]]
    img_num <- tmp[2] |> stringr::str_split(".jpg") |> _[[1]][1]
    img_noisy_dir <- paste0(tmp[1], "/train_noisy")
    
    for (noise_c in c(0.1, 0.3)) {
        
        img_noisy_path <- file.path(img_noisy_dir, paste0(img_num, "_", noise_c, ".jpg"))
        
        noise_additive <- rnorm(N*N, sd=img_sd*noise_c) |> matrix(nrow=N, ncol=N)
        img_noisy <- image(img + noise_additive, col=grey(seq(0,1,length=256)))
        save.image(img_noisy, img_noisy_path, quality=1)
    }
    
    img_noisy
}

img_nums <- sub(".jpg", "", list.files("../train_noiseless/") )

##### Results for when noise is independent of image #####
if (FALSE) {  # Toggle on to run denoising with BMA_cs0
    img_nums_subset <- img_nums[c(1,7,9)]  # for fast testing
    for (img_num in img_nums_subset) {
        for (noise_c in c(5, 10, 15, 20, 25, 30)) {
            
            img_noisy_path <- paste0('../train_noisy_independent/', img_num, '_', noise_c, '.png')
            print(img_noisy_path)
            img_noisy <- img_noisy_path |> load.image() |> grayscale() |> _[,,1,1]  # (N, N)
            nr <- nrow(img_noisy)
            nc <- ncol(img_noisy)
            dimension <- c(nr, nc)  # should always be 256, 256
            
            hyper0 <- hyper_default(img_noisy, dimension)
            step <- 0
            print(glue::glue("Before BMA_cs with step={step}"))
            BMA_cs <- tree_fit(img_noisy, dimension, hyper0, step) |> matrix(nrow = nr, ncol = nc)
            fdir <- file.path(glue::glue('BMA_cs{step}_independent_denoised'))
            fn <- file.path(fdir, glue::glue('BMA_cs{step}_{img_num}_{noise_c}.png'))
            BMA_cs |> as.cimg() |> imager::save.image(fn)
        }
    }
}

# Load BMA_cs results -----------------------------------------------------------------

GetFilesAndCreateDFIndep <- function(method = 'gbr_prune', res_path = file.path('')) {
    res_path_method <- file.path(res_path, glue::glue('{method}_independent_denoised'))
    
    list.files(res_path_method) |> 
        lapply(\(fn) {
            print(file.path(res_path_method, fn))
            tmp <- fn |> strsplit(method) |> _[[1]][2] |>  strsplit("_") |> _[[1]][-1]
            img_num <- tmp[1] |> as.integer()
            noise_c <- tmp[2] |> strsplit(".png") |> _[[1]][1] |> as.numeric()
            img_method <- file.path(res_path_method, fn) |> load.image() |> _[, , 1, 1]
            
            fn_true <- file.path('..', 'train_noiseless', paste0(img_num, '.jpg'))
            fn_noisy <- file.path('..', 'train_noisy_independent', paste0(img_num, '_', noise_c, '.png'))
            img_noisy <- fn_noisy |> load.image() |> _[, , 1, 1]
            img_true <- fn_true |> load.image() |> _[, , 1, 1]
            
            mse_noisy <- mse(img_noisy, img_true)
            mae_noisy <- mae(img_noisy, img_true)
            mse_test <- mse(img_method, img_true)
            mae_test <- mae(img_method, img_true)
            
            tibble(`image MSE`=mse_noisy, `test MSE`=mse_test, `image MAE`=mae_noisy, `test MAE`=mae_test) |> 
                mutate(img=img_num, noise_c=noise_c, method=method, .before=1)
        }) |> 
        reduce(rbind)
}
BMA_cs1_df_indep <- GetFilesAndCreateDFIndep("BMA_cs1")




# Load Gradient Boost results -----------------------------------------------------------------

GetFilesAndCreateDF_GBR_soft <- function(method = 'gbr_prune', res_path = '', is_cs=FALSE) {
    res_path_method <- res_path #|> file.path('gbr_independent_denoised')
    if (is_cs) {
        res_path_method <- res_path #|> file.path('gbr_independent_denoised_cs')
        method <- 'gbrCS_prune'
    }
    threshapp <- ifelse(grepl('soft', res_path), 'soft', 'hard')
    
    list.files(res_path_method) |> 
        lapply(\(fn) {
            print(file.path(res_path_method, fn))
            tmp <- fn |> strsplit('_') |> _[[1]]
            tmp <- tmp[-1] |> readr::parse_number()
            prune <- tmp[1] |> as.numeric() 
            lr <- tmp[2]
            img_num <- tmp[3] |> as.integer()
            noise_c <- tmp[4] |> as.integer()
            method_str <- glue::glue('{method}{prune}_lr{lr}')
            method_str <- paste0(method, prune, '_', threshapp, '_lr', lr)
            fn_method <- file.path(res_path_method, fn)
            fn_true <- file.path('..', 'train_noiseless', paste0(img_num, '.jpg'))
            fn_noisy <- file.path('..', 'train_noisy_independent', paste0(img_num, '_', noise_c, '.png'))
            if (!file.exists(fn_true) || !file.exists(fn_method) || !file.exists(fn_noisy)) {
                if (!file.exists(fn_true)) { print(glue::glue("Does not exist: {fn_true}"))}
                if (!file.exists(fn_method)) { print(glue::glue("Does not exist: {fn_method}"))}
                if (!file.exists(fn_noisy)) { print(glue::glue("Does not exist: {fn_noisy}"))}
                return(NULL)
            }
            
            img_method <- fn_method |> load.image() |> _[, , 1, 1]
            img_noisy <- fn_noisy |> load.image() |> _[, , 1, 1]
            img_true <- fn_true |> load.image() |> _[, , 1, 1]
            
            mse_noisy <- mse(img_noisy, img_true)
            mae_noisy <- mae(img_noisy, img_true)
            mse_test <- mse(img_method, img_true)
            mae_test <- mae(img_method, img_true)
            
            tibble(`image MSE`=mse_noisy, `test MSE`=mse_test, `image MAE`=mae_noisy, `test MAE`=mae_test) |> 
                mutate(img=img_num, noise_c=noise_c, method=method_str, .before=1)
        }) |> reduce(rbind)
}

gbr_df_indep_early <- GetFilesAndCreateDF_GBR_soft(method = 'gbr_prune', res_path = 'res_ind_earlystop')



# Plot -----------------------------------------------------------------

img_noise_c <- inner_join(BMA_cs1_df_indep, gbr_df_indep_early, by=c('img', 'noise_c'))[, c('img', 'noise_c')] |> 
    dplyr::distinct()
inner_df <- rbind(BMA_cs1_df_indep |> dplyr::filter(img%in%img_noise_c$img, noise_c%in%img_noise_c$noise_c), 
                  gbr_df_indep_early |> dplyr::filter(img%in%img_noise_c$img, noise_c%in%img_noise_c$noise_c))

img_sds <- sapply(img_nums, \(img_num) {
    img_path <- file.path('..', 'train_noiseless', paste0(img_num, '.jpg'))
    obs_true <- img_path |> load.image() # |> grayscale()
    img_sd <- sd(obs_true)
    img_sd
})
df_img_sds <- tibble(img=as.integer(img_nums), noiseless_img_sd=img_sds)


p_msediffperimage <- inner_df |>
    dplyr::select(img, noise_c, `image MSE`, method, `test MSE`) |> 
    filter(method %in% c('gbr_prune0.2_lr0.05', "BMA_cs1")) |>
    filter(noise_c %in% c(5, 15, 25)) |>
    distinct() |> 
    mutate(method=stringr::str_replace(method, "gbr", "GBR")) |> 
    mutate(method=stringr::str_replace(method, "bma", "BMA")) |> 
    pivot_wider(names_from=method, values_from=`test MSE`) |> 
    left_join(df_img_sds, by='img') |>
    mutate(difference = BMA_cs1 - GBR_prune0.2_lr0.05) |> 
    mutate(`noise std dev` = sprintf('%02d / 255', noise_c)) |> 
    ggplot(aes(noiseless_img_sd, 1000*difference)) + 
    geom_point(alpha=0.5) + 
    geom_smooth(method='lm') + 
    geom_hline(yintercept=0, color = "black", linewidth=0.5) +
    facet_wrap(~`noise std dev`, nrow=1, labeller="label_both", scales="free_x") + 
    labs(y="1000 * MSE difference (BMA - GBR)", x='Noiseless image standard deviation', title='Per-image MSE difference') +
    theme_bw()
p_msediffperimage

if (FALSE) {
    ggsave("mse_diff_perimage.png", p_msediffperimage, height=8, width=7)
    ggsave("mse_diff_perimage_7x4.png", p_msediffperimage, height=4, width=7)
    ggsave("mse_diff_perimage_7x3.png", p_msediffperimage, height=3, width=7)
}
