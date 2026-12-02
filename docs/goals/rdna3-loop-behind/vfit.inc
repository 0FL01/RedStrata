// Private cold-only, no wrap. Calibrate per channel from pass-aligned native
// V on the first input chunk only. Compare same deep prompt V with identity
// vs an affine future-row publisher; current attention always sees real V1.
static const int vf_mode=std::atoi(std::getenv("LB_V_FIT") ?: "0");
static int vf_count;
static float* vf_params;
static std::array<std::vector<float>,12> vf_samples;
static void vf_observe(const float* v,int il,bool teacher,void* stream) {
    if(vf_mode!=2) return;
    if(vf_count<2) throw std::runtime_error("too few V calibration rows");
    if(!vf_params) ck(cudaMalloc((void**)&vf_params,2*12*1024*sizeof(float)),"V map");
    auto& x=vf_samples.at(il); std::vector<float> y;
    auto& out=teacher?y:x; out.resize(vf_count*1024);
    ck(cudaMemcpyAsync(out.data(),v,out.size()*sizeof(float),cudaMemcpyDeviceToHost,cs(stream)),"V calibration");
    ck(cudaStreamSynchronize(cs(stream)),"V calibration fence");
    if(!teacher) return;
    std::array<float,2048> map;
    for(int j=0;j<1024;++j) {
        double sx=0,sy=0,sxx=0,sxy=0;
        for(int i=0;i<vf_count;++i) {
            double a=x[i*1024+j], b=y[i*1024+j]; sx+=a; sy+=b; sxx+=a*a; sxy+=a*b;
        }
        double ridge=.05*sxx+1e-8;
        map[j]=(sxy-sx*sy/vf_count+ridge)/(sxx-sx*sx/vf_count+ridge);
        map[1024+j]=(sy-map[j]*sx)/vf_count;
        if(!std::isfinite(map[j])||!std::isfinite(map[1024+j])) throw std::runtime_error("invalid V map");
    }
    ck(cudaMemcpyAsync(vf_params+2*il*1024,map.data(),sizeof(map),cudaMemcpyHostToDevice,cs(stream)),"publish V map");
    ck(cudaStreamSynchronize(cs(stream)),"publish V map fence");
}
static __global__ void vf_write(const float* v,const float* map,int8_t* codes,__half* scales) {
    const int j=blockIdx.x*32+threadIdx.x;
    const float x=map[j]*v[j]+map[j+1024]; float mx=fabsf(x);
    for(int d=16;d;d/=2) mx=fmaxf(mx,__shfl_xor(mx,d,32));
    const float scale=mx/127.f;
    if(!threadIdx.x) scales[blockIdx.x]=__float2half(scale);
    codes[j]=(int8_t)fminf(127.f,fmaxf(-127.f,rintf(scale>0.f?x/scale:0.f)));
}
