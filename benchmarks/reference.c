#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <float.h>
#include <stdlib.h>
#include <time.h>
#include <stdint.h>

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
static void filter(int n, int t, const double *restrict a, const double *restrict b,
                   const double *restrict e, double *restrict p, double *restrict w) {
    for (int i=0;i<n;i++)
        if (!(a[i]>=0 && a[i]<=1 && b[i]>=0 && b[i]<=1)) exit(1);
    for (int i=0;i<2*t;i++)
        if (!(e[i]>=DBL_MIN && e[i]<=DBL_MAX/2)) exit(1);
    for (int i=0;i<n;i++) p[i]=w[i]=e[0]/(e[0]+e[1]);
    for (int j=1;j<t;j++) {
        for (int i=0;i<n;i++) {
            double v=p[i], q=v*a[i]+(1-v)*(1-b[i]), z=q*e[2*j];
            p[i]=z/(z+(1-q)*e[2*j+1]);
            w[i]+=p[i];
        }
    }
}
int main(void) {
    int n,t;
    if(scanf("%d%d",&n,&t)!=2 || n<1 || t<1 || n>1000000 || t>1000000) return 1;
    double *a=calloc(4*n+2*t,sizeof(double));
    if(!a) return 1;
    double *b=a+n,*e=b+n,*p=e+2*t,*w=p+n;
    for(int i=0;i<2*n+2*t;i++) if(scanf("%lf",a+i)!=1) return 1;
    for(int run=0;run<11;run++){
        uint64_t start=now();
        for(int j=0;j<64;j++){
            filter(n,t,a,b,e,p,w);
            __asm__ volatile("" : : "r"(p),"r"(w) : "memory");
        }
        uint64_t elapsed=now()-start;
        if(run>=2) printf("%llu\n",(unsigned long long)elapsed);
    }
    for(int i=0;i<2*n;i++) printf("%.17g\n",p[i]);
    free(a);
}
