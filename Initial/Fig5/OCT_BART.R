library(imager)
library(magick)
library(BART)

scale01 <- function(img, a=NULL, b=NULL) {
    if (is.null(a)) { a <- min(img) }
    if (is.null(b)) { b <- max(img) }
    (img - a) / (b - a + 1e-12)
}
    
taskID <- 1L  # An integer from 1L to 18L

img_dir <- "OCT_rect/"
sample_image <- load.image(file.path(img_dir, as.character(taskID), "1.png"))
sample_image_min <- min(sample_image)
sample_image_max <- max(sample_image)
sample_image_01 <- scale01(sample_image, sample_image_min, sample_image_max)
original_image <- load.image(file.path(img_dir, as.character(taskID), "average.png"))
original_image_01 <- scale01(original_image, sample_image_min, sample_image_max)
h <- nrow(sample_image)
w <- ncol(sample_image)
X <- expand.grid(x1 = 1:w, x2 = 1:h)
y <- as.vector(sample_image)
print(glue::glue('{str(sample_image_01)} sample_image_01'))
print(glue::glue('{str(original_image_01)} original_image_01'))

fn2_noise <- file.path("res_rect", glue::glue("BART_{taskID}.png"))
cat(fn2_noise, "\n")

print("before wbart()")
start.time <- Sys.time()
bart_model <- wbart(X, y, ntree = 2L, nskip = 0L, ndpost = 10L, keepevery = 1L, printevery=1L)  # Toggle for fast run
# bart_model <- wbart(X, y, ntree = 200L, nskip = 5000L, ndpost = 1000L, keepevery = 10L)  # Toggle for full run
end.time <- Sys.time()
time.taken <- end.time - start.time
print(paste('time.taken:', time.taken))
print("after wbart()")

denoised_img <- predict(bart_model, X) |> colMeans() |> matrix(nrow = h, ncol = w, byrow = FALSE)
mse <- mean((denoised_img - original_image_01[,,1,1])^2)
write.table(mse, file.path("res_rect", glue::glue("BART_mse_{taskID}.txt")))

# Clip values to [0, 1] to ensure valid grayscale
denoised_img[denoised_img < 0] <- 0
denoised_img[denoised_img > 1] <- 1
# Save the image
save.image(as.cimg(denoised_img), fn2_noise)


