// Read-bandwidth ceiling on Phoenix: uint4 grid-stride reduction over a buffer, varying grid; hipMalloc vs hipHostMalloc/registered.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <algorithm>
#define CK(x) do{auto e=(x); if(e!=hipSuccess){printf("err %s line %d\n",hipGetErrorString(e),__LINE__); exit(1);}}while(0)
template<int UNROLL>
__global__ void rd(const uint4* __restrict__ p, size_t n, unsigned* out){
  unsigned acc=0; size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x, st=(size_t)gridDim.x*blockDim.x;
  for(; i+ (UNROLL-1)*st < n; i+=UNROLL*st){
    uint4 v[UNROLL];
#pragma unroll
    for(int u=0;u<UNROLL;u++) v[u]=p[i+u*st];
#pragma unroll
    for(int u=0;u<UNROLL;u++) acc^=v[u].x^v[u].y^v[u].z^v[u].w;
  }
  for(; i<n; i+=st){uint4 v=p[i]; acc^=v.x^v.y^v.z^v.w;}
  if(acc==0x12345678) out[0]=acc;
}
// row-chunked: each block reads a contiguous chunk (like gemv rows)
__global__ void rdchunk(const uint4* __restrict__ p, size_t per_block, unsigned* out){
  unsigned acc=0; const uint4* b=p+blockIdx.x*per_block;
  for(size_t i=threadIdx.x;i<per_block;i+=blockDim.x){uint4 v=b[i]; acc^=v.x^v.y^v.z^v.w;}
  if(acc==0x12345678) out[0]=acc;
}
int main(int argc,char**argv){
  size_t MB=argc>1?atoi(argv[1]):512; size_t bytes=MB<<20; size_t n=bytes/16;
  unsigned* out; CK(hipMalloc(&out,4));
  hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
  struct Buf{const char* name; void* p;};
  std::vector<Buf> bufs;
  void* d; CK(hipMalloc(&d,bytes)); CK(hipMemset(d,1,bytes)); bufs.push_back({"hipMalloc",d});
  void* h; CK(hipHostMalloc(&h,bytes,hipHostMallocMapped)); memset(h,1,bytes); void* hd; CK(hipHostGetDevicePointer(&hd,h,0)); bufs.push_back({"hostMallocMapped",hd});
  void* r=aligned_alloc(4096,bytes); memset(r,1,bytes); CK(hipHostRegister(r,bytes,hipHostRegisterMapped|hipHostRegisterReadOnly)); void* rd_; CK(hipHostGetDevicePointer(&rd_,r,0)); bufs.push_back({"registeredRO",rd_});
  for(auto& B: bufs){
    for(int grid: {12,24,48,96,192,384,768,1536}) for(int bs: {256}) {
      auto run=[&](int it){ for(int k=0;k<it;k++) hipLaunchKernelGGL(rd<4>,dim3(grid),dim3(bs),0,0,(const uint4*)B.p,n,out); };
      run(2); CK(hipDeviceSynchronize());
      std::vector<float> ts; for(int rep=0;rep<7;rep++){ CK(hipEventRecord(a)); run(3); CK(hipEventRecord(b)); CK(hipEventSynchronize(b)); float ms; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/3);} std::sort(ts.begin(),ts.end());
      printf("%-18s grid=%5d bs=%d  %7.2f GB/s (median of 7, %.3f ms)\n",B.name,grid,bs,bytes/ts[3]/1e6,ts[3]);
    }
    // small-kernel efficiency: 12 MB chunks (an expert-slot launch) and 1.2 MB (controller)
    for(size_t sub: {(size_t)12<<20,(size_t)3<<20,(size_t)1200<<10,(size_t)300<<10}){
      int grid=288; size_t per=sub/16/grid;
      const int it=200; size_t off=0;
      CK(hipEventRecord(a));
      for(int k=0;k<it;k++){ hipLaunchKernelGGL(rdchunk,dim3(grid),dim3(256),0,0,(const uint4*)((char*)B.p+off),per,out); off=(off+sub)%(bytes-sub); off&=~(size_t)4095;}
      CK(hipEventRecord(b)); CK(hipEventSynchronize(b)); float ms; CK(hipEventElapsedTime(&ms,a,b));
      printf("%-18s back-to-back %6zu KB launches: %6.1f us/launch  %6.2f GB/s\n",B.name,sub>>10,ms*1000/it,sub*it/ms/1e6);
    }
  }
  return 0;
}
