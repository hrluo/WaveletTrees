library(imager)
library(magick)

scale01 <- function(img, a=NULL, b=NULL) {
    if (is.null(a)) { a <- min(img) }
    if (is.null(b)) { b <- max(img) }
    (img - a) / (b - a + 1e-12)
}

taskID <- 0L   # an integer between 0 - 1199

img_dir <- "train_noisy_independent/"
files <- list.files(img_dir)
fn <- tools::file_path_sans_ext(files[taskID + 1])  # R is 1-indexed
print(glue::glue('fn: {fn}'))
img_num_noise_c <- fn
sample_image <- load.image(file.path(img_dir, paste0(fn, ".png")))
sample_image_min <- min(sample_image)
sample_image_max <- max(sample_image)
sample_image_01 <- scale01(sample_image, sample_image_min, sample_image_max)
img_num <- strsplit(fn, '_')[[1]][1]
original_image <- load.image(file.path('train_noiseless', paste0(img_num, ".jpg")))
original_image_01 <- scale01(original_image, sample_image_min, sample_image_max)
h <- nrow(sample_image)
w <- ncol(sample_image)
X <- expand.grid(x1 = 1:w, x2 = 1:h)
y <- as.vector(sample_image)
print(glue::glue('{str(sample_image_01)} sample_image_01'))
print(glue::glue('{str(original_image_01)} original_image_01'))

mse <- function(x, obs){ mean((obs - x)^2) }
mae <- function(x, obs){ mean(abs(obs - x)) }

print(glue::glue('img_num: {img_num}'))

img_noisy <- sample_image_01[,,1,1]

nr <- nrow(img_noisy)
nc <- ncol(img_noisy)
dimension <- c(nr, nc)

library(WARP, lib.loc="bld")  # install R package from https://github.com/dcbdan/WARP

hyper0 <- hyper_default(img_noisy, dimension)
step <- 0  # set to 0 for to run WARP with no cycle spinning
print(glue::glue('before BMA_cs with step={step}'))
BMA_cs <- tree_fit(img_noisy, dimension, hyper0, step) |> matrix(nrow = nr, ncol = nc)
BMA_cs_cimg <- BMA_cs |> as.cimg() 
BMA_cs_cimg |> imager::save.image(file.path('res', glue::glue('BMA_cs{step}_{img_num}.png')))

mse <- mean((BMA_cs_cimg[,,1,1] - original_image_01[,,1,1])^2)
write.table(mse, file.path("res", glue::glue("BMA_cs{step}_mse_{img_num}.txt")))
