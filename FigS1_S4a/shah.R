




# This R code implements the SHAH (SHape-Adaptive Haar) wavelet
# transform for images, and accompanies the article

# "SHAH: SHape-Adaptive Haar wavelet transform for images with 
# application to classification"

# by Piotr Fryzlewicz and Catherine Timmermans (2014), available
# from

# http://stats.lse.ac.uk/fryzlewicz/shah/shah.pdf

# Copyright 2014 Piotr Fryzlewicz, p.fryzlewicz@lse.ac.uk
# This program is distributed under the terms of the GNU General Public License

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details. See 
# <http://www.gnu.org/licenses/> for a copy of the GNU General
# Public License.


# Datasets used can be downloaded from

# http://stats.lse.ac.uk/fryzlewicz/shah/datasets.zip

# Unzip and use the "load" command to load into R. Description of datasets:
# w0 - clean image from Example 1; w1 - noisy
# teddy256 - clean image from Example 2; nteddy256 - noisy

# The function "den.2s" is a good place to start, e.g. try
if (FALSE) {
    z <- den.2s(w1)
    image(z$im.rec)
}

if (FALSE) {
    str(w1)
    
    z <- den.2s(obs_raw)
    
    par(mfrow = c(2,2))
    plot_image(obs_true, "obs_true")  # plot_image() taken from warp.R
    plot_image(obs_raw, "obs_raw")
    plot_image(z$im.rec, "shah_no_cs?")
    plot_image(z$im.rec, "same")
    
    mse(z$im.rec)
}



uh.bu.2d <- function(im) {
    
    # Performs the SHAH decomposition of image im. Out of the
    # objects it returns, most are needed for the inverse transform
    # and should not be directly accessed by the user, except for
    # decomp.hist[3,1,], which contains the values of the SHAH coefficients
    # of image im in the order they were obtained. See also comments
    # within the body of the function.
    
    # Initialisation
    
    d <- dim(im)
    m <- d[1]
    n <- d[2]
    
    if ((m == 1) | (n == 1)) stop("both dimensions should be at least 2") 
    
    noe <- 2 * m * n - m - n     # number of edges
    
    # Weights
    
    weights <- im - im + 1
    
    # Edges
    
    edges <- matrix(0, noe, 2)
    
    # Columns: From, to.
    
    for (i in 1:(m-1))
        for (j in 1:(n-1)) {
            edges[2*((i-1)*(n-1)+j)-1, 1:2] <- c((i-1)*n+j, (i-1)*n+j+1)
            edges[2*((i-1)*(n-1)+j), 1:2] <- c((i-1)*n+j, i*n+j)
        }
    
    for (i in 1:(m-1))
        edges[2*(m-1)*(n-1)+i, 1:2] <- c(i*n, (i+1)*n)
    
    for (i in 1:(n-1))
        edges[(m-1)*(2*n-1)+i, 1:2] <- c(n*(m-1)+i, n*(m-1)+i+1)
    
    # Decomposition history
    
    decomp.hist <- array(0, dim=c(3, 2, n*m-1))
    
    # Rows of each 3 x 2 matrix comprising decomp.hist: 
    # nodes of edge
    # filter coeffs used to decompose the nodes
    # (detail coeff, detail weight) of the decomposition
    
    
    # Vectorised image and weights
    
    vec.im <- as.numeric(t(im))
    vec.weights <- as.numeric(t(weights))
    
    # Decomposition
    
    for (s in 1:(n*m-1)) {
        
        a <- vec.weights[edges[,1]]
        b <- vec.weights[edges[,2]]
        
        h1 <- 1/sqrt(1 + (a/b)^2)
        h2 <- -1/sqrt(1 + (b/a)^2)
        
        l1 <- -h2
        l2 <- h1
        
        details <- h1 * vec.im[edges[,1]] + h2 * vec.im[edges[,2]]
        details.min.ind <- which.min(abs(details))
        smooth.at.min <- l1[details.min.ind] * vec.im[edges[details.min.ind,1]] + 
            l2[details.min.ind] * vec.im[edges[details.min.ind,2]]
        
        det.weight.at.min <- h1[details.min.ind] * vec.weights[edges[details.min.ind,1]] + 
            h2[details.min.ind] * vec.weights[edges[details.min.ind,2]]
        sm.weight.at.min <- l1[details.min.ind] * vec.weights[edges[details.min.ind,1]] + 
            l2[details.min.ind] * vec.weights[edges[details.min.ind,2]]
        
        decomp.hist[1,,s] <- edges[details.min.ind,]
        decomp.hist[2,,s] <- c(h1[details.min.ind], h2[details.min.ind])
        decomp.hist[3,,s] <- c(details[details.min.ind], det.weight.at.min)
        
        eating.up <- min(edges[details.min.ind,])
        eaten.up <- max(edges[details.min.ind,])
        
        vec.im[eating.up] <- smooth.at.min
        vec.im[eaten.up] <- details[details.min.ind]
        
        vec.weights[eating.up] <- sm.weight.at.min
        vec.weights[eaten.up] <- det.weight.at.min
        
        ind <- which(edges == eaten.up)
        edges[ind] <- eating.up
        d <- dim(edges)[1]
        rows.changed <- union(ind[ind > d] - d, ind[ind <= d])
        rows.changed.equal <- rows.changed[edges[rows.changed,1] == edges[rows.changed,2]]		
        edges <- edges[-rows.changed.equal,]
        
        if (length(edges) == 2) edges <- matrix(edges, 1, 2)
        
    }
    
    list(d = dim(im), decomp.hist=decomp.hist, vec.im=vec.im, vec.weights=vec.weights)
    
}


uh.bu.2d.8n <- function(im) {
    
    # This is the same as uh.bu.2d except it uses 8 neighbours 
    # (W, NW, N, NE, E, SE, S, SW) rather than 4 (W, N, E, S).
    
    # Initialisation
    
    d <- dim(im)
    m <- d[1]
    n <- d[2]
    
    if ((m == 1) | (n == 1)) stop("both dimensions should be at least 2") 
    
    noe <- 4 * m * n - 3 * m - 3 * n + 2    # number of edges
    
    # Weights
    
    weights <- im - im + 1
    
    # Edges
    
    edges <- matrix(0, noe, 2)
    
    # Columns: From, to.
    
    for (i in 1:(m-1))
        for (j in 1:(n-1)) {
            edges[4*((i-1)*(n-1)+j)-3, 1:2] <- c((i-1)*n+j, (i-1)*n+j+1)
            edges[4*((i-1)*(n-1)+j)-2, 1:2] <- c((i-1)*n+j, i*n+j)
            edges[4*((i-1)*(n-1)+j)-1, 1:2] <- c((i-1)*n+j+1, i*n+j)
            edges[4*((i-1)*(n-1)+j), 1:2] <- c((i-1)*n+j, i*n+j+1)
        }
    
    for (i in 1:(m-1))
        edges[4*(m-1)*(n-1)+i, 1:2] <- c(i*n, (i+1)*n)
    
    for (i in 1:(n-1))
        edges[(m-1)*(4*n-3)+i, 1:2] <- c(n*(m-1)+i, n*(m-1)+i+1)
    
    # Decomposition history
    
    decomp.hist <- array(0, dim=c(3, 2, n*m-1))
    
    # Rows of each 3 x 2 matrix comprising decomp.hist: 
    # nodes of edge
    # filter coeffs used to decompose the nodes
    # (detail coeff, detail weight) of the decomposition
    
    
    # Vectorised image and weights
    
    vec.im <- as.numeric(t(im))
    vec.weights <- as.numeric(t(weights))
    
    # Decomposition
    
    for (s in 1:(n*m-1)) {
        
        a <- vec.weights[edges[,1]]
        b <- vec.weights[edges[,2]]
        
        h1 <- 1/sqrt(1 + (a/b)^2)
        h2 <- -1/sqrt(1 + (b/a)^2)
        l1 <- -h2
        l2 <- h1
        
        details <- h1 * vec.im[edges[,1]] + h2 * vec.im[edges[,2]]
        details.min.ind <- which.min(abs(details))
        smooth.at.min <- l1[details.min.ind] * vec.im[edges[details.min.ind,1]] + 
            l2[details.min.ind] * vec.im[edges[details.min.ind,2]]
        
        det.weight.at.min <- h1[details.min.ind] * vec.weights[edges[details.min.ind,1]] + 
            h2[details.min.ind] * vec.weights[edges[details.min.ind,2]]
        sm.weight.at.min <- l1[details.min.ind] * vec.weights[edges[details.min.ind,1]] + 
            l2[details.min.ind] * vec.weights[edges[details.min.ind,2]]
        
        decomp.hist[1,,s] <- edges[details.min.ind,]
        decomp.hist[2,,s] <- c(h1[details.min.ind], h2[details.min.ind])
        decomp.hist[3,,s] <- c(details[details.min.ind], det.weight.at.min)
        
        eating.up <- min(edges[details.min.ind,])
        eaten.up <- max(edges[details.min.ind,])
        
        vec.im[eating.up] <- smooth.at.min
        vec.im[eaten.up] <- details[details.min.ind]
        
        vec.weights[eating.up] <- sm.weight.at.min
        vec.weights[eaten.up] <- det.weight.at.min
        
        ind <- which(edges == eaten.up)
        edges[ind] <- eating.up
        d <- dim(edges)[1]
        rows.changed <- union(ind[ind > d] - d, ind[ind <= d])
        rows.changed.equal <- rows.changed[edges[rows.changed,1] == edges[rows.changed,2]]		
        edges <- edges[-rows.changed.equal,]
        if (length(edges) == 2) edges <- matrix(edges, 1, 2)
        
    }
    
    list(d = dim(im), decomp.hist=decomp.hist, vec.im=vec.im, vec.weights=vec.weights)
    
}


uh.bu.2d.mult <- function(im, p = .01) {
    
    # The same as uh.bu.2d but removes multiple non-overlapping 
    # edges at once. The number of edges removed is up to p * the 
    # remaining number of nodes. Requires R package "plyr".
    
    # Initialisation
    
    d <- dim(im)
    m <- d[1]
    n <- d[2]
    
    if ((m == 1) | (n == 1)) stop("both dimensions should be at least 2") 
    
    noe <- 2 * m * n - m - n   # number of edges
    
    # Weights
    
    weights <- im - im + 1
    
    # Edges
    
    edges <- matrix(0, noe, 2)
    
    # Columns: From, to.
    
    for (i in 1:(m-1))
        for (j in 1:(n-1)) {
            edges[2*((i-1)*(n-1)+j)-1, 1:2] <- c((i-1)*n+j, (i-1)*n+j+1)
            edges[2*((i-1)*(n-1)+j), 1:2] <- c((i-1)*n+j, i*n+j)
        }
    
    for (i in 1:(m-1))
        edges[2*(m-1)*(n-1)+i, 1:2] <- c(i*n, (i+1)*n)
    
    for (i in 1:(n-1))
        edges[(m-1)*(2*n-1)+i, 1:2] <- c(n*(m-1)+i, n*(m-1)+i+1)
    
    # Decomposition history
    
    decomp.hist <- array(0, dim=c(3, 2, n*m-1))
    
    # Rows of each 3 x 2 matrix comprising decomp.hist: 
    # nodes of edge
    # filter coeffs used to decompose the nodes
    # (detail coeff, detail weight) of the decomposition
    
    
    # Vectorised image and weights
    
    vec.im <- as.numeric(t(im))
    vec.weights <- as.numeric(t(weights))
    
    # Decomposition
    
    steps.left <- n*m-1
    
    current.step <- 0
    
    while (dim(edges)[1]) {
        
        max.current.steps <- ceiling(p * steps.left)
        
        removable.nodes <- rep(1, max(edges))
        
        a <- vec.weights[edges[,1]]
        b <- vec.weights[edges[,2]]
        
        h1 <- 1/sqrt(1 + (a/b)^2)
        h2 <- -1/sqrt(1 + (b/a)^2)
        l1 <- -h2
        l2 <- h1
        
        details <- h1 * vec.im[edges[,1]] + h2 * vec.im[edges[,2]]
        
        ord.det <- order(abs(details))
        
        edge.indices.2b.removed <- 1
        traverse.edges.index <- 1
        removable.nodes[edges[ord.det[1],1]] <- removable.nodes[edges[ord.det[1],2]] <- 0
        
        while  ( (length(edge.indices.2b.removed) < max.current.steps) & (traverse.edges.index < noe) ) {
            traverse.edges.index <- traverse.edges.index + 1
            if (removable.nodes[edges[ord.det[traverse.edges.index],1]] & removable.nodes[edges[ord.det[traverse.edges.index],2]]) {
                edge.indices.2b.removed <- c(edge.indices.2b.removed, traverse.edges.index)
                removable.nodes[edges[ord.det[traverse.edges.index],1]] <- removable.nodes[edges[ord.det[traverse.edges.index],2]] <- 0
            }
        }
        
        details.min.ind <- ord.det[edge.indices.2b.removed]
        
        no.of.current.steps <- length(edge.indices.2b.removed)
        
        smooth.at.min <- l1[details.min.ind] * vec.im[edges[details.min.ind,1]] + 
            l2[details.min.ind] * vec.im[edges[details.min.ind,2]]
        
        det.weight.at.min <- h1[details.min.ind] * vec.weights[edges[details.min.ind,1]] + 
            h2[details.min.ind] * vec.weights[edges[details.min.ind,2]]
        sm.weight.at.min <- l1[details.min.ind] * vec.weights[edges[details.min.ind,1]] + 
            l2[details.min.ind] * vec.weights[edges[details.min.ind,2]]
        
        decomp.hist[1,,(current.step+1):(current.step+no.of.current.steps)] <- t(edges[details.min.ind,])
        decomp.hist[2,1,(current.step+1):(current.step+no.of.current.steps)] <- h1[details.min.ind]
        decomp.hist[2,2,(current.step+1):(current.step+no.of.current.steps)] <- h2[details.min.ind]
        decomp.hist[3,1,(current.step+1):(current.step+no.of.current.steps)] <- details[details.min.ind]
        decomp.hist[3,2,(current.step+1):(current.step+no.of.current.steps)] <- det.weight.at.min
        
        eating.up <- apply(matrix(edges[details.min.ind,], no.of.current.steps, 2), 1, min)
        eaten.up <- apply(matrix(edges[details.min.ind,], no.of.current.steps, 2), 1, max)
        
        vec.im[eating.up] <- smooth.at.min
        vec.im[eaten.up] <- details[details.min.ind]
        
        vec.weights[eating.up] <- sm.weight.at.min
        vec.weights[eaten.up] <- det.weight.at.min
        
        edges <- mapvalues(edges, eaten.up, eating.up)
        
        #		Comment: mapvalues requires package plyr
        
        edges <- edges[edges[,1] != edges[,2],]
        
        if (length(edges) == 2) edges <- matrix(edges, 1, 2)
        
        noe <- dim(edges)[1]
        steps.left <- steps.left - no.of.current.steps
        current.step <- current.step + no.of.current.steps
        
    }
    
    list(d = dim(im), decomp.hist=decomp.hist, vec.im=vec.im, vec.weights=vec.weights)
    
}





uh.bu.2d.partial <- function(im, M = 1000) {
    
    # The same as uh.bu.2d but only examines up to
    # M edges at each iteration. The edges are chosen
    # at random from all available edges.
    
    # Initialisation
    
    d <- dim(im)
    m <- d[1]
    n <- d[2]
    
    if ((m == 1) | (n == 1)) stop("both dimensions should be at least 2") 
    
    noe <- 2 * m * n - m - n     # number of edges
    
    # Weights
    
    weights <- im - im + 1
    
    # Edges
    
    edges <- matrix(0, noe, 2)
    
    # Columns: From, to.
    
    for (i in 1:(m-1))
        for (j in 1:(n-1)) {
            edges[2*((i-1)*(n-1)+j)-1, 1:2] <- c((i-1)*n+j, (i-1)*n+j+1)
            edges[2*((i-1)*(n-1)+j), 1:2] <- c((i-1)*n+j, i*n+j)
        }
    
    for (i in 1:(m-1))
        edges[2*(m-1)*(n-1)+i, 1:2] <- c(i*n, (i+1)*n)
    
    for (i in 1:(n-1))
        edges[(m-1)*(2*n-1)+i, 1:2] <- c(n*(m-1)+i, n*(m-1)+i+1)
    
    # Decomposition history
    
    decomp.hist <- array(0, dim=c(3, 2, n*m-1))
    
    # Rows of each 3 x 2 matrix comprising decomp.hist: 
    # nodes of edge
    # filter coeffs used to decompose the nodes
    # (detail coeff, detail weight) of the decomposition
    
    
    # Vectorised image and weights
    
    vec.im <- as.numeric(t(im))
    vec.weights <- as.numeric(t(weights))
    
    # Decomposition
    
    for (s in 1:(n*m-1)) {
        
        d <- dim(edges)[1]
        act.ind <- sample.int(d, min(M,d))
        
        a <- vec.weights[edges[act.ind,1]]
        b <- vec.weights[edges[act.ind,2]]
        
        h1 <- 1/sqrt(1 + (a/b)^2)
        h2 <- -1/sqrt(1 + (b/a)^2)
        l1 <- -h2
        l2 <- h1
        
        details <- h1 * vec.im[edges[act.ind,1]] + h2 * vec.im[edges[act.ind,2]]
        details.min.ind <- which.min(abs(details))
        smooth.at.min <- l1[details.min.ind] * vec.im[edges[act.ind[details.min.ind],1]] + 
            l2[details.min.ind] * vec.im[edges[act.ind[details.min.ind],2]]
        
        det.weight.at.min <- h1[details.min.ind] * vec.weights[edges[act.ind[details.min.ind],1]] + 
            h2[details.min.ind] * vec.weights[edges[act.ind[details.min.ind],2]]
        sm.weight.at.min <- l1[details.min.ind] * vec.weights[edges[act.ind[details.min.ind],1]] + 
            l2[details.min.ind] * vec.weights[edges[act.ind[details.min.ind],2]]
        
        decomp.hist[1,,s] <- edges[act.ind[details.min.ind],]
        decomp.hist[2,,s] <- c(h1[details.min.ind], h2[details.min.ind])
        decomp.hist[3,,s] <- c(details[details.min.ind], det.weight.at.min)
        
        eating.up <- min(edges[act.ind[details.min.ind],])
        eaten.up <- max(edges[act.ind[details.min.ind],])
        
        vec.im[eating.up] <- smooth.at.min
        vec.im[eaten.up] <- details[details.min.ind]
        
        vec.weights[eating.up] <- sm.weight.at.min
        vec.weights[eaten.up] <- det.weight.at.min
        
        ind <- which(edges == eaten.up)
        edges[ind] <- eating.up
        rows.changed <- union(ind[ind > d] - d, ind[ind <= d])
        rows.changed.equal <- rows.changed[edges[rows.changed,1] == edges[rows.changed,2]]		
        edges <- edges[-rows.changed.equal,]
        
        if (length(edges) == 2) edges <- matrix(edges, 1, 2)
        
    }
    
    list(d = dim(im), decomp.hist=decomp.hist, vec.im=vec.im, vec.weights=vec.weights)
    
}



uh.bu.2d.rec <- function(u) {
    
    # The inverse SHAH; u is an object returned by any of the
    # functions uh.bu.2d.* (or its suitable modification, e.g.
    # via thresholding).
    
    n <- length(u$vec.im)
    
    for (i in (n-1):1) {
        
        ind <- u$decomp.hist[1,,i]
        
        u$decomp.hist[3,2,i] <- u$vec.im[min(ind)]
        
        u$vec.im[ind[2]] <- sum(u$decomp.hist[2,2:1,i] *
                                    u$decomp.hist[3,,i])
        u$vec.im[ind[1]] <- sum(u$decomp.hist[2,,i] *
                                    c(1,-1) * u$decomp.hist[3,,i])
        
        
    }
    
    t(matrix(u$vec.im, u$d[2], u$d[1]))
    
}

wire.sub.image <- function(pi) {
    
    # Creates edges for sub-images based on their pixel indices.
    # Needed in uh.bu.2d.2s; otherwise not to be used directly.
    
    d <- dim(pi)
    m <- d[1]
    n <- d[2]
    
    noe <- 2 * m * n - m - n
    edges <- matrix(0, noe, 2)
    
    for (i in 1:(m-1)) for (j in 1:(n-1)) {
        edges[2*((i-1)*(n-1)+j)-1,] <- c(pi[i,j], pi[i,j+1])
        edges[2*((i-1)*(n-1)+j),] <- c(pi[i,j], pi[i+1,j])
    }
    
    for (i in 1:(m-1))
        edges[2*(m-1)*(n-1)+i,] <- c(pi[i,n], pi[i+1,n])
    
    for (i in 1:(n-1))
        edges[(m-1)*(2*n-1)+i,] <- c(pi[m,i], pi[m,i+1])
    
    edges
    
}


uh.bu.2d.2s <- function(im, N = 2^ceiling(logb((dim(im)[1])^(1/3), 2))) {
    
    # The same as uh.bu.2d, but a two-stage algorithm: first on small 
    # subimages of side size N, then on the resulting n/N x n/N image.
    # im must be n x n. Make sure n is divisible by N.
    
    d <- dim(im)
    n <- d[1]
    
    pi <- t(matrix(1:(n^2), n, n))
    
    decomp.hist <- array(0, dim=c(3, 2, n^2-1))
    
    # Rows of each 3 x 2 matrix comprising decomp.hist: 
    # nodes of edge
    # filter coeffs used to decompose the nodes
    # (detail coeff of the decomp, 0) of the decomposition
    
    vec.im <- as.numeric(t(im))
    vec.weights <- rep(1, n^2)
    
    steps <- 1
    
    # 1st Scale of the decomposition
    
    for (i in 1:(n/N)) for (j in 1:(n/N)) {
        
        sub.pi <- pi[((i-1)*N+1):(i*N), ((j-1)*N+1):(j*N)]
        sub.edges <- wire.sub.image(sub.pi)
        
        for (s in 1:(N^2-1)) {
            
            a <- vec.weights[sub.edges[,1]]
            b <- vec.weights[sub.edges[,2]]
            
            h1 <- 1/sqrt(1 + (a/b)^2)
            h2 <- -1/sqrt(1 + (b/a)^2)
            l1 <- -h2
            l2 <- h1
            
            details <- h1 * vec.im[sub.edges[,1]] + h2 * vec.im[sub.edges[,2]]
            details.min.ind <- which.min(abs(details))
            smooth.at.min <- l1[details.min.ind] * vec.im[sub.edges[details.min.ind,1]] + 
                l2[details.min.ind] * vec.im[sub.edges[details.min.ind,2]]
            
            sm.weight.at.min <- l1[details.min.ind] * vec.weights[sub.edges[details.min.ind,1]] + 
                l2[details.min.ind] * vec.weights[sub.edges[details.min.ind,2]]
            
            decomp.hist[1,,steps] <- sub.edges[details.min.ind,]
            decomp.hist[2,,steps] <- c(h1[details.min.ind], h2[details.min.ind])
            decomp.hist[3,1,steps] <- details[details.min.ind]
            
            steps <- steps + 1
            
            eating.up <- min(sub.edges[details.min.ind,])
            eaten.up <- max(sub.edges[details.min.ind,])
            
            vec.im[eating.up] <- smooth.at.min
            vec.im[eaten.up] <- details[details.min.ind]
            
            vec.weights[eating.up] <- sm.weight.at.min
            vec.weights[eaten.up] <- 0
            
            ind <- which(sub.edges == eaten.up)
            sub.edges[ind] <- eating.up
            d <- dim(sub.edges)[1]
            rows.changed <- union(ind[ind > d] - d, ind[ind <= d])
            rows.changed.equal <- rows.changed[sub.edges[rows.changed,1] == sub.edges[rows.changed,2]]		
            sub.edges <- sub.edges[-rows.changed.equal,]
            
            if (length(sub.edges) == 2) sub.edges <- matrix(sub.edges, 1, 2)
            
        }
    }
    
    # 2nd Scale of the decomposition
    
    sub.pi <- pi[seq(from=1, by=N, to=n), seq(from=1, by=N, to=n)]
    sub.edges <- wire.sub.image(sub.pi)
    
    for (s in 1:((n/N)^2-1)) {
        
        a <- vec.weights[sub.edges[,1]]
        b <- vec.weights[sub.edges[,2]]
        
        h1 <- 1/sqrt(1 + (a/b)^2)
        h2 <- -1/sqrt(1 + (b/a)^2)
        l1 <- -h2
        l2 <- h1
        
        details <- h1 * vec.im[sub.edges[,1]] + h2 * vec.im[sub.edges[,2]]
        details.min.ind <- which.min(abs(details))
        smooth.at.min <- l1[details.min.ind] * vec.im[sub.edges[details.min.ind,1]] + 
            l2[details.min.ind] * vec.im[sub.edges[details.min.ind,2]]
        
        sm.weight.at.min <- l1[details.min.ind] * vec.weights[sub.edges[details.min.ind,1]] + 
            l2[details.min.ind] * vec.weights[sub.edges[details.min.ind,2]]
        
        decomp.hist[1,,steps] <- sub.edges[details.min.ind,]
        decomp.hist[2,,steps] <- c(h1[details.min.ind], h2[details.min.ind])
        decomp.hist[3,1,steps] <- details[details.min.ind]
        
        steps <- steps + 1
        
        eating.up <- min(sub.edges[details.min.ind,])
        eaten.up <- max(sub.edges[details.min.ind,])
        
        vec.im[eating.up] <- smooth.at.min
        vec.im[eaten.up] <- details[details.min.ind]
        
        vec.weights[eating.up] <- sm.weight.at.min
        vec.weights[eaten.up] <- 0
        
        ind <- which(sub.edges == eaten.up)
        sub.edges[ind] <- eating.up
        d <- dim(sub.edges)[1]
        rows.changed <- union(ind[ind > d] - d, ind[ind <= d])
        rows.changed.equal <- rows.changed[sub.edges[rows.changed,1] == sub.edges[rows.changed,2]]		
        sub.edges <- sub.edges[-rows.changed.equal,]
        
        if (length(sub.edges) == 2) sub.edges <- matrix(sub.edges, 1, 2)
        
    }
    
    list(d = dim(im), decomp.hist=decomp.hist, vec.im=vec.im, vec.weights=vec.weights)
    
}


est.noise <- function(im) {
    
    # Estimates the standard deviation of iid Gaussian noise
    # in image im via Median Absolute Deviation.
    
    d1 <- as.numeric(diff(im))
    d2 <- as.numeric(diff(t(im)))
    d <- c(d1, d2)
    mad(d/sqrt(2))
    
}

den.2s <- function(im, N = 4, thresh = "hard") {
    
    # Image denoising of image im using the two-stage 
    # SHAH algorithm as implemented in uh.bu.2d.2s; N is 
    # a parameter required by that function, and thresh
    # is the type of thresholding (options as in the body
    # of the function below). Threshold choice as described
    # in Section 3 of the paper. The reconstructed image
    # is in im.rec.
    
    d <- dim(im)
    
    im.dec <- uh.bu.2d.2s(im, N)
    sigma.hat <- est.noise(im)
    
    ord <- order(abs(im.dec$decomp.hist[3,1,]))
    
    coef.tail <- 0
    j <- 1
    
    if (thresh == "hard") {
        
        while ((sigma.hat^2 * d[1]^2 > coef.tail) & (j < d[1]^2)) {
            
            coef.tail <- coef.tail + im.dec$decomp.hist[3,1,ord[j]]^2
            j <- j + 1
            
        }
        
        j <- j - 1
        
        th <- 0
        
        if (j) {
            
            th <- abs(im.dec$decomp.hist[3,1,ord[j]])
            im.dec$decomp.hist[3,1,ord[1:j]] <- 0
            
        }
        
    }
    
    if (thresh == "soft") {
        
        if (sigma.hat^2) {
            coef.tail <- im.dec$decomp.hist[3,1,ord[j]]^2 * (d[1]^2 - 1)
            j <- j + 1
        }
        
        while ((sigma.hat^2 * d[1]^2 > coef.tail) & (j < d[1]^2)) {
            
            coef.tail <- coef.tail + (im.dec$decomp.hist[3,1,ord[j]]^2 - im.dec$decomp.hist[3,1,ord[j-1]]^2) * (d[1]^2 - j)
            j <- j + 1
            
        }
        
        j <- j - 1
        
        th <- 0
        
        if (j) {
            
            th <- abs(im.dec$decomp.hist[3,1,ord[j]])
            im.dec$decomp.hist[3,1,] <- sign(im.dec$decomp.hist[3,1,]) * pmax(0, abs(im.dec$decomp.hist[3,1,]) - th)
            
        }
        
    }
    
    im.rec <- uh.bu.2d.rec(im.dec)
    
    list(im.dec = im.dec, sigma.hat = sigma.hat, im.rec = im.rec, th = th, no.of.coeffs = d[1]^2-j)
    
}

den.2s.avg <- function(im, N = 4, thresh = "hard", sigma = NULL, n = 10) {
    
    # den.2s averaged over n images, each of which is the
    # original image im plus iid Gaussian noise with mean
    # zero and std dev sigma.
    
    sigma.hat <- est.noise(im)
    m <- dim(im)[1]
    
    res <- matrix(0, m, m)
    
    if (is.null(sigma)) sigma <- sigma.hat/2
    
    for (i in 1:n) {
        
        tmp <- im + matrix(rnorm(m^2), m, m) * sigma
        tmp.den <- den.2s(tmp, N, thresh)$im.rec
        res <- res + tmp.den
    }
    
    res <- res/n
    
    res
    
}


ht <- function(decomp.obj, lambda) {
    
    # Hard thresholding of an object returned by uh.bu.2d.*,
    # threshold level lambda. Returns an object of the same
    # class.
    
    tmp <- decomp.obj$decomp.hist[3,1,]
    tmp <- tmp * (abs(tmp) > lambda)
    decomp.obj$decomp.hist[3,1,] <- tmp
    
    list(d = decomp.obj$d, decomp.hist=decomp.obj$decomp.hist, vec.im=decomp.obj$vec.im, 
         vec.weights=decomp.obj$vec.weights)
    
}


st <- function(decomp.obj, lambda) {
    
    # Soft thresholding of an object returned by uh.bu.2d.*,
    # threshold level lambda. Returns an object of the same
    # class.
    
    tmp <- decomp.obj$decomp.hist[3,1,]
    tmp <- sign(tmp) * pmax(0, abs(tmp) - lambda)
    decomp.obj$decomp.hist[3,1,] <- tmp
    
    list(d = decomp.obj$d, decomp.hist=decomp.obj$decomp.hist, vec.im=decomp.obj$vec.im, 
         vec.weights=decomp.obj$vec.weights)
    
}



uh.bu.3d <- function(vid) {
    
    # 3-dimensional SHAH for 'video' vid. Can be slow, but
    # similar tricks as in the 2-d case can be implemented.
    
    # Initialisation
    
    d <- dim(vid)
    m <- d[1]
    n <- d[2]
    o <- d[3]
    
    if ((m == 1) | (n == 1) | (o == 1)) stop("all dimensions should be at least 2") 
    
    noe <- 3 * m * n * o - m * n - m * o - n * o      # number of edges
    
    # Weights
    
    weights <- vid - vid + 1
    
    # Edges
    
    edges <- matrix(0, noe, 2)
    
    # Columns: From, to.
    
    for (k in 1:(o-1))
        for (j in 1:(n-1))
            for (i in 1:(m-1)) {
                edges[3*((k-1)*(n-1)*(m-1)+(j-1)*(m-1)+i)-2,1:2] <- c((k-1)*m*n+(j-1)*m+i, (k-1)*m*n+(j-1)*m+i+1)
                edges[3*((k-1)*(n-1)*(m-1)+(j-1)*(m-1)+i)-1,1:2] <- c((k-1)*m*n+(j-1)*m+i, (k-1)*m*n+(j-1)*m+i+m)
                edges[3*((k-1)*(n-1)*(m-1)+(j-1)*(m-1)+i),1:2] <- c((k-1)*m*n+(j-1)*m+i, (k-1)*m*n+(j-1)*m+i+m*n)
                
            }				
    
    for (k in 1:(o-1))
        for (j in 1:(n-1)) {
            edges[3*(o-1)*(n-1)*(m-1)+2*((k-1)*(n-1)+j)-1,1:2] <- c((k-1)*m*n+j*m, (k-1)*m*n+(j+1)*m)
            edges[3*(o-1)*(n-1)*(m-1)+2*((k-1)*(n-1)+j),1:2] <- c((k-1)*m*n+j*m, (k-1)*m*n+j*m+m*n)
        }				
    
    for (k in 1:(o-1))
        for (i in 1:(m-1)) {
            edges[3*(o-1)*(n-1)*(m-1)+2*(o-1)*(n-1)+2*((k-1)*(m-1)+i)-1,1:2] <- c((k-1)*m*n+(n-1)*m+i, (k-1)*m*n+(n-1)*m+i+1)
            edges[3*(o-1)*(n-1)*(m-1)+2*(o-1)*(n-1)+2*((k-1)*(m-1)+i),1:2] <- c((k-1)*m*n+(n-1)*m+i, (k-1)*m*n+(n-1)*m+i+m*n)
        }				
    
    for (j in 1:(n-1))
        for (i in 1:(m-1)) {
            edges[3*(o-1)*(n-1)*(m-1)+2*(o-1)*(n-1)+2*(o-1)*(m-1)+2*((j-1)*(m-1)+i)-1,1:2] <- c((o-1)*m*n+(j-1)*m+i, (o-1)*m*n+(j-1)*m+i+1)
            edges[3*(o-1)*(n-1)*(m-1)+2*(o-1)*(n-1)+2*(o-1)*(m-1)+2*((j-1)*(m-1)+i),1:2] <- c((o-1)*m*n+(j-1)*m+i, (o-1)*m*n+(j-1)*m+i+m)
        }				
    
    for (k in 1:(o-1))
        edges[3*(o-1)*(n-1)*(m-1)+2*(o-1)*(n-1)+2*(o-1)*(m-1)+2*(n-1)*(m-1)+k,1:2] <- c(k*m*n, (k+1)*m*n)
    
    for (j in 1:(n-1))
        edges[3*(o-1)*(n-1)*(m-1)+2*(o-1)*(n-1)+2*(o-1)*(m-1)+2*(n-1)*(m-1)+o-1+j,1:2] <- c((o-1)*m*n+j*m, (o-1)*m*n+(j+1)*m)
    
    for (i in 1:(m-1))
        edges[3*(o-1)*(n-1)*(m-1)+2*(o-1)*(n-1)+2*(o-1)*(m-1)+2*(n-1)*(m-1)+o-1+n-1+i,1:2] <- c((o-1)*m*n+(n-1)*m+i, (o-1)*m*n+(n-1)*m+i+1)
    
    
    
    # Decomposition history
    
    decomp.hist <- array(0, dim=c(3, 2, n*m*o-1))
    
    # Rows of each 3 x 2 matrix comprising decomp.hist: 
    # nodes of edge
    # filter coeffs used to decompose the nodes
    # (detail coeff, detail weight) of the decomposition
    
    
    # Vectorised video and weights
    
    vec.im <- as.numeric(vid)
    vec.weights <- as.numeric(weights)
    
    # Decomposition
    
    for (s in 1:(n*m*o-1)) {
        
        a <- vec.weights[edges[,1]]
        b <- vec.weights[edges[,2]]
        
        h1 <- 1/sqrt(1 + (a/b)^2)
        h2 <- -1/sqrt(1 + (b/a)^2)
        
        l1 <- -h2
        l2 <- h1
        
        details <- h1 * vec.im[edges[,1]] + h2 * vec.im[edges[,2]]
        details.min.ind <- which.min(abs(details))
        smooth.at.min <- l1[details.min.ind] * vec.im[edges[details.min.ind,1]] + 
            l2[details.min.ind] * vec.im[edges[details.min.ind,2]]
        
        det.weight.at.min <- h1[details.min.ind] * vec.weights[edges[details.min.ind,1]] + 
            h2[details.min.ind] * vec.weights[edges[details.min.ind,2]]
        sm.weight.at.min <- l1[details.min.ind] * vec.weights[edges[details.min.ind,1]] + 
            l2[details.min.ind] * vec.weights[edges[details.min.ind,2]]
        
        decomp.hist[1,,s] <- edges[details.min.ind,]
        decomp.hist[2,,s] <- c(h1[details.min.ind], h2[details.min.ind])
        decomp.hist[3,,s] <- c(details[details.min.ind], det.weight.at.min)
        
        eating.up <- min(edges[details.min.ind,])
        eaten.up <- max(edges[details.min.ind,])
        
        vec.im[eating.up] <- smooth.at.min
        vec.im[eaten.up] <- details[details.min.ind]
        
        vec.weights[eating.up] <- sm.weight.at.min
        vec.weights[eaten.up] <- det.weight.at.min
        
        ind <- which(edges == eaten.up)
        edges[ind] <- eating.up
        d <- dim(edges)[1]
        rows.changed <- union(ind[ind > d] - d, ind[ind <= d])
        rows.changed.equal <- rows.changed[edges[rows.changed,1] == edges[rows.changed,2]]		
        edges <- edges[-rows.changed.equal,]
        
        if (length(edges) == 2) edges <- matrix(edges, 1, 2)
        
    }
    
    list(d = dim(vid), decomp.hist=decomp.hist, vec.im=vec.im, vec.weights=vec.weights)
    
}



uh.bu.3d.rec <- function(u) {
    
    # Inverse 3-d SHAH.
    
    n <- length(u$vec.im)
    
    for (i in (n-1):1) {
        
        ind <- u$decomp.hist[1,,i]
        
        u$decomp.hist[3,2,i] <- u$vec.im[min(ind)]
        
        u$vec.im[ind[2]] <- sum(u$decomp.hist[2,2:1,i] *
                                    u$decomp.hist[3,,i])
        u$vec.im[ind[1]] <- sum(u$decomp.hist[2,,i] *
                                    c(1,-1) * u$decomp.hist[3,,i])
        
        
    }
    
    array(u$vec.im, c(u$d[1], u$d[2], u$d[3]))
    
}

num.values <- function(pos, neg) {
    
    #	Requires R package "unbalhaar"
    #	Computes the numerical values of the positive and negative parts of a SHAH vector, as a function of their sizes
    
    z <- unbal.haar.vector(c(1, pos, pos+neg))
    pos <- z[1]
    neg <- z[length(z)]
    
    list(pos=pos, neg=neg)
    
}
