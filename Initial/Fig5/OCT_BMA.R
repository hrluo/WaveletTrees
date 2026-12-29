library(imager)
library(magick)

scale01 <- function(img, a=NULL, b=NULL) {
    if (is.null(a)) { a <- min(img) }
    if (is.null(b)) { b <- max(img) }
    (img - a) / (b - a + 1e-12)
}
    
img_num <- 1L  # An integer from 1L to 18L

img_dir <- "OCT_rect/"
sample_image <- load.image(file.path(img_dir, as.character(img_num), "1.png"))
sample_image_min <- min(sample_image)
sample_image_max <- max(sample_image)
sample_image_01 <- scale01(sample_image, sample_image_min, sample_image_max)
original_image <- load.image(file.path(img_dir, as.character(img_num), "average.png"))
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
BMA_cs_cimg |> imager::save.image(file.path('res_rect', glue::glue('BMA_cs{step}_{img_num}.png')))

mse <- mean((BMA_cs_cimg[,,1,1] - original_image_01[,,1,1])^2)
write.table(mse, file.path("res_rect", glue::glue("BMA_cs{step}_mse_{img_num}.txt")))
