#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <float.h>
#include <math.h>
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
    enum { L=256 };
    for(int start=0;start<n;start+=L) {
        double stay[L]={0}, enter[L]={0}, post[L], mass[L];
        int width=n-start<L?n-start:L;
        for(int i=0;i<width;i++) {
            stay[i]=a[start+i];
            enter[i]=1-b[start+i];
        }
        for(int i=0;i<L;i++) post[i]=mass[i]=e[0]/(e[0]+e[1]);
        for(int j=1;j<t;j++) {
            for(int i=0;i<L;i++) {
                double v=post[i], q=v*stay[i]+(1-v)*enter[i], z=q*e[2*j];
                post[i]=z/(z+(1-q)*e[2*j+1]);
                mass[i]+=post[i];
            }
        }
        for(int i=0;i<width;i++) {p[start+i]=post[i];w[start+i]=mass[i];}
    }
}
static void variance(int n, int t, double target, const double *restrict a, const double *restrict b,
                     const double *restrict e, double *restrict p, double *restrict w) {
    if(!(target>0 && isfinite(target))) exit(1);
    for(int i=0;i<n;i++) if(!(a[i]>=0 && b[i]>=0 && a[i]+b[i]<1)) exit(1);
    for(int j=0;j<t;j++) if(!(e[j]>=0 && isfinite(e[j]))) exit(1);
    enum { L=32 };
    for(int start=0;start<n;start+=L) {
        double alpha[L]={0}, beta[L]={0}, omega[L], h[L], mass[L]={0};
        int width=n-start<L?n-start:L;
        for(int i=0;i<width;i++){alpha[i]=a[start+i];beta[i]=b[start+i];}
        for(int i=0;i<L;i++){
            omega[i]=(1-alpha[i]-beta[i])*target;
            h[i]=target;
        }
        for(int j=0;j<t;j++){
            for(int i=0;i<L;i++){
                mass[i]+=h[i];
                h[i]=omega[i]+alpha[i]*e[j]+beta[i]*h[i];
            }
        }
        for(int i=0;i<width;i++){p[start+i]=h[i];w[start+i]=mass[i];}
    }
    for(int i=0;i<n;i++) if(!(isfinite(p[i]) && isfinite(w[i]))) exit(1);
}
int main(void) {
    int n,t;
    double target;
    if(scanf("%d%d%lf",&n,&t,&target)!=3 || n<1 || t<1 || n>1000000 || t>1000000) return 1;
    int m=target==0?2*t:t;
    double *a=calloc(4*n+m,sizeof(double));
    if(!a) return 1;
    double *b=a+n,*e=b+n,*p=e+m,*w=p+n;
    for(int i=0;i<2*n+m;i++) if(scanf("%lf",a+i)!=1) return 1;
    for(int run=0;run<11;run++){
        uint64_t start=now();
        if(target==0) filter(n,t,a,b,e,p,w);
        else variance(n,t,target,a,b,e,p,w);
        __asm__ volatile("" : : "r"(p),"r"(w) : "memory");
        uint64_t elapsed=now()-start;
        if(run>=2) printf("%llu\n",(unsigned long long)elapsed);
    }
    for(int i=0;i<2*n;i++) printf("%.17g\n",p[i]);
    free(a);
}
