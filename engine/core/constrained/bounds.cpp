// Refit an AABB tree with stable face order. Narrow phase remains in libigl.
#include <algorithm>
#include <cmath>
#include <vector>
struct Box {
    double low[3], high[3];
    bool overlaps(const Box& b) const {
        for (int i=0;i<3;i++)
            if (low[i]>b.high[i] || high[i]<b.low[i]) return false;
        return true;
    }
    void extend(const Box& b) {
        for (int i=0;i<3;i++) {
            low[i]=std::min(low[i],b.low[i]);
            high[i]=std::max(high[i],b.high[i]);
        }
    }
};
struct V { double x,y,z; };
static V diff(V p,V q) {return {p.x-q.x,p.y-q.y,p.z-q.z};}
static double dot(V p,V q) {return p.x*q.x+p.y*q.y+p.z*q.z;}
static bool apart(const V* a,const V* b) {
    const V e=diff(a[1],a[0]),f=diff(a[2],a[0]);
    const V n{e.y*f.z-e.z*f.y,e.z*f.x-e.x*f.z,e.x*f.y-e.y*f.x};
    const double eps=1.e-8*(1+std::sqrt(dot(n,n)));
    const double p=dot(n,diff(b[0],a[0]));
    const double q=dot(n,diff(b[1],a[0]));
    const double r=dot(n,diff(b[2],a[0]));
    return (p>eps && q>eps && r>eps)||(p< -eps && q< -eps && r< -eps);
}
extern "C" int candidates(int size, const V* tris, const int* faces,
                          const int* order,const unsigned char* active,
                          int cap,int* pairs) {
    int base=1,count=0;
    while(base<size) base*=2;
    std::vector<Box> bounds(base*2);
    for(int j=0;j<base;j++){
        const V* tri=tris+3*order[std::min(j,size-1)];
        auto &b=bounds[base+j];
        b={ {tri->x,tri->y,tri->z},{tri->x,tri->y,tri->z} };
        for(int k=1;k<3;k++){
            V v=tri[k];
            b.extend({{v.x,v.y,v.z},{v.x,v.y,v.z}});
        }
    }
    for(int j=base-1;j>0;j--) {
        bounds[j]=bounds[2*j];
        bounds[j].extend(bounds[2*j+1]);
    }
    for(int j=0;j<size;j++) {
        int i=order[j];
        if(!active[i]) continue;
        const Box& p=bounds[base+j];
        int stack[64]={1},top=1;
        while(top){
            int node=stack[--top];
            if(!p.overlaps(bounds[node])) continue;
            if(node<base){
                stack[top++]=2*node;
                stack[top++]=2*node+1;
                continue;
            }
            if(node-base>=size) continue;
            int k=order[node-base];
            if(i>=k && active[k]) continue;
            bool shares=false;
            for(int a=0;a<3;a++) for(int b=0;b<3;b++)
                shares |= faces[3*i+a]==faces[3*k+b];
            if(shares || apart(tris+3*i,tris+3*k) || apart(tris+3*k,tris+3*i)) continue;
            if(count>=cap) return -1;
            pairs[2*count]=std::min(i,k);
            pairs[2*count+1]=std::max(i,k);
            count++;
        }
    }
    return count;
}
