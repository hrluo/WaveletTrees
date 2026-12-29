library(imager)
library(magick)
library(BART)

# Simulate SLURM environment variable (or use Sys.getenv("SLURM_ARRAY_TASK_ID"))
taskID <- 0  # an integer in 0-1199

img_dir <- "train_noisy_independent/" # "train_noisy/" or 'aa/'
files <- list.files(img_dir)
fn <- tools::file_path_sans_ext(files[taskID + 1])  # R is 1-indexed
img_num_noise_c <- fn
sample_image <- load.image(file.path(img_dir, paste0(fn, ".png")))
h <- nrow(sample_image)
w <- ncol(sample_image)
X <- expand.grid(x1 = 1:w, x2 = 1:h)
y <- as.vector(sample_image)

cat("img_num_noise_c:", img_num_noise_c, "=======================\n")
out_dir <- "res_BART"

if (!dir.exists(out_dir)) {
  dir.create(out_dir)
  print(paste("Directory '", out_dir, "' created successfully."))
}
fn2_noise <- sprintf("%s/BART_%s.png", out_dir, img_num_noise_c)
cat(fn2_noise, "\n")

if (file.exists(fn2_noise)) {
    print(paste('File', fn2_noise, 'exists'))
} else {
    print("before wbart()")
    start.time <- Sys.time()
    bart_model <- wbart(X, y,
                        ntree = 2L,  # 200L
                        nskip = 5L,  # 5000L
                        ndpost = 10L,  # 1000L
                        keepevery = 10L)
    end.time <- Sys.time()
    time.taken <- end.time - start.time
    print(paste('time.taken:', time.taken))
    print("after wbart()")

    denoised_img <- predict(bart_model, X) |> colMeans() |> matrix(nrow = h, ncol = w, byrow = FALSE)

    # Clip values to [0, 1] to ensure valid grayscale
    denoised_img[denoised_img < 0] <- 0
    denoised_img[denoised_img > 1] <- 1
    # Save the image
    save.image(as.cimg(denoised_img), fn2_noise)
}
