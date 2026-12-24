// Deterministic z-buffer and general per-corner interpolation.
#include <algorithm>
#include <cmath>
extern "C" void paint(int w,int h,int nf,const int *f,const float *pos,int stride,const float *attr,float *out,float *depth,int both){
    for(int i=0;i<nf;i++){
        int a=f[i*3],b=f[i*3+1],c=f[i*3+2];
        const float *A=pos+a*3,*B=pos+b*3,*C=pos+c*3;
        float u=B[0]-A[0],v=B[1]-A[1],s=C[0]-A[0],t=C[1]-A[1],den=u*t-v*s;
        if(std::abs(den)<1e-9f||(!both&&den>0))continue;
        int left=std::max(0,int(std::ceil(std::min({A[0],B[0],C[0]})))),right=std::min(w-1,int(std::floor(std::max({A[0],B[0],C[0]}))));
        int top=std::max(0,int(std::ceil(std::min({A[1],B[1],C[1]})))),bottom=std::min(h-1,int(std::floor(std::max({A[1],B[1],C[1]}))));
        for(int y=top;y<=bottom;y++)for(int x=left;x<=right;x++){
            float rb=((x-A[0])*t-(y-A[1])*s)/den,rc=(u*(y-A[1])-v*(x-A[0]))/den,ra=1-rb-rc;
            if(ra<-.00001f||rb<-.00001f||rc<-.00001f)continue;
            float z=ra*A[2]+rb*B[2]+rc*C[2];int k=y*w+x;
            if(z<=depth[k])continue;
            depth[k]=z;
            for(int j=0;j<stride;j++)out[k*stride+j]=ra*attr[a*stride+j]+rb*attr[b*stride+j]+rc*attr[c*stride+j];
        }
    }
}
