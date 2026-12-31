# Read identical doubles without decimal conversion by R's scan().
f <- file(commandArgs(trailingOnly=TRUE)[1], "rb")
read <- function(n) readBin(f, "double", n=n, endian="little")
n <- read(1)
t <- read(1)
target <- read(1)
a <- read(n)
b <- read(n)
e <- read(if (target == 0) 2*t else t)
close(f)
kernel <- function() {
    if (target == 0) {
        stopifnot(all(a>=0 & a<=1 & b>=0 & b<=1),
                  all(e>=.Machine$double.xmin & e<=.Machine$double.xmax/2))
        enter <- 1-b
        p <- rep(e[1]/(e[1]+e[2]),n)
        w <- p
        for (j in seq(3,2*t,2)) {
            q <- p*a+(1-p)*enter
            z <- q*e[j]
            p <- z/(z+(1-q)*e[j+1])
            w <- w+p
        }
    } else {
        stopifnot(is.finite(target), target>0, all(a>=0 & b>=0 & a+b<1),all(is.finite(e) & e>=0))
        omega <- (1-a-b)*target
        p <- rep(target,n)
        w <- numeric(n)
        for (v in e) {
            w <- w+p
            p <- omega+a*v+b*p
        }
        stopifnot(all(is.finite(p)),all(is.finite(w)))
    }
    c(p,w)
}
for (i in 1:11) {
    start <- Sys.time()
    out <- kernel()
    elapsed <- as.numeric(difftime(Sys.time(),start,units="secs"))
    if(i>2) cat(sprintf("%.0f\n",elapsed*1e9))
}
cat(sprintf("%.17g",out),sep="\n")
