library(imager)
library(magick)
library(BART)

scale01 <- function(img, a=NULL, b=NULL) {
    if (is.null(a)) { a <- min(img) }
    if (is.null(b)) { b <- max(img) }
    (img - a) / (b - a + 1e-12)
}

taskID <- 0L  # an integer between 0 - 1199

img_dir <- "train_noisy_independent/"
files <- list.files(img_dir)
fn <- tools::file_path_sans_ext(files[taskID + 1])  # R is 1-indexed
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
y <- as.vector(sample_image_01)

cat("img_num_noise_c:", img_num_noise_c, "=======================\n")
fn2_noise <- sprintf("res/BART_%s.png", img_num_noise_c)
# fn2_noise <- sprintf("Freq/DCC_BSDS/BART_denoised/BART_%s.png", img_num_noise_c)
cat(fn2_noise, "\n")

if (file.exists(fn2_noise)) {
    print(paste('File', fn2_noise, 'exists'))
} else {
    print("before wbart()")
    start.time <- Sys.time()
    bart_model <- wbart(X, y, ntree = 2L, nskip = 0L, ndpost = 2, keepevery = 1L)  # toggle on for fast run
    # bart_model <- wbart(X, y, ntree = 200L, nskip = 5000L, ndpost = 1000L, keepevery = 10L)  # toggle on for full run
    end.time <- Sys.time()
    time.taken <- end.time - start.time
    print(paste('time.taken:', time.taken))
    print("after wbart()")

    denoised_img <- predict(bart_model, X) |> colMeans() |> matrix(nrow = h, ncol = w, byrow = FALSE)
    print(str(denoised_img))
    mse <- mean((denoised_img - original_image_01[,,1,1])^2)
    print(glue::glue('MSE: {mse}'))
    write.table(mse, file.path("res", glue::glue("BART_mse_{img_num_noise_c}.txt")))

    # Clip values to [0, 1] to ensure valid grayscale
    denoised_img[denoised_img < 0] <- 0
    denoised_img[denoised_img > 1] <- 1
    # Save the image
    save.image(as.cimg(denoised_img), fn2_noise)
}
