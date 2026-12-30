# Serialize Rcpp cache access with an OS-owned lock. A persistent lock file is
# harmless: the operating system releases ownership when its process exits.
with_frechet_cache <- function(root, load) {
  local_library <- file.path(root, "runtime/r-library")
  if (dir.exists(local_library)) .libPaths(unique(c(local_library, .libPaths())))
  if (!requireNamespace("filelock", quietly=TRUE)) {
    stop("R package 'filelock' is required; install filelock from CRAN")
  }
  timeout <- suppressWarnings(as.numeric(Sys.getenv("FRECHET_CACHE_LOCK_TIMEOUT_MS", "600000")))
  if (length(timeout)!=1L || !is.finite(timeout) || timeout<0 || timeout>.Machine$integer.max) {
    stop("FRECHET_CACHE_LOCK_TIMEOUT_MS must be between 0 and 2147483647")
  }
  cache_root <- file.path(root, "benchmark/rcpp_cache_v2")
  dir.create(cache_root, recursive=TRUE, showWarnings=FALSE)
  if (!dir.exists(cache_root)) stop("Cannot create Rcpp cache directory: ", cache_root)
  lock_path <- file.path(cache_root, "loader.lck")
  lock <- filelock::lock(lock_path, timeout=timeout)
  if (is.null(lock)) {
    stop("Timed out after ", timeout, " ms waiting for Rcpp cache lock: ", lock_path)
  }
  on.exit(filelock::unlock(lock), add=TRUE)

  # R can be killed while a compiler child survives. Never reuse that child's
  # generation: a dirty marker forces the next owner to use a separate cache.
  working <- file.path(cache_root, "in_progress.rds")
  current <- file.path(cache_root, "current.rds")
  dirty <- file.exists(working)
  if (dirty) {
    abandoned <- tempfile("abandoned-", tmpdir=cache_root, fileext=".rds")
    if (!file.rename(working, abandoned)) stop("Cannot preserve interrupted cache marker")
  }
  generation <- NULL
  if (!dirty && file.exists(current)) {
    saved <- tryCatch(readRDS(current), error=function(e) NULL)
    if (is.character(saved) && length(saved)==1L && !is.na(saved) &&
        grepl("^generation-[A-Za-z0-9]+$", saved) &&
        dir.exists(file.path(cache_root, saved))) generation <- saved
  }
  if (is.null(generation)) {
    path <- tempfile("generation-", tmpdir=cache_root)
    if (!dir.create(path)) stop("Cannot create private Rcpp cache generation")
    generation <- basename(path)
  }
  cache <- file.path(cache_root, generation)
  # A partial marker is also enough to force recovery after a hard kill.
  saveRDS(list(pid=Sys.getpid(), generation=generation), working)
  value <- load(cache)
  temporary <- tempfile("current-", tmpdir=cache_root, fileext=".rds")
  saveRDS(generation, temporary)
  if (!file.rename(temporary, current)) stop("Cannot publish completed Rcpp cache")
  if (unlink(working)!=0L) stop("Cannot clear completed Rcpp cache marker")
  invisible(value)
}
