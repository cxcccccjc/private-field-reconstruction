"""Optional CUDA 12.9 double precision accelerator for the fixed OSCAR mask fit. No private randomization changes."""

import os, sys, ctypes as c, numpy as np
from pathlib import Path

src = r"""
extern "C" __global__ void loss_grad(const double* __restrict__ p, const double* __restrict__ obs,
        const double* __restrict__ bias, double* grad,int M,int K,int R) {
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    if(u>=M*K)return;
    int i=u/K, j=u%K;
    double z=0;
    for(int a=0;a<R;a++) z+=p[i*R+a]*p[M*R+a*K+j];
    double s=1./(1.+exp(-z));
    double y=0.5*s+0.5*bias[j];
    grad[u]=(obs[u]==0.?1./(1.-y):-1./y)*0.5*s*(1.-s);
}
extern "C" __global__ void penalty(const double* p,double* norm,int M,int K,int R) {
    int j=threadIdx.x;
    int stop=blockIdx.x?(M+K)*R:M*R;
    double t=0;
    for(int i=(blockIdx.x?M*R:0)+j;i<stop;i+=256){double x=p[i];t+=x*x;}
    __shared__ double sum[256];
    sum[j]=t; __syncthreads();
    for(int r=128;r>0;r>>=1){if(j<r)sum[j]+=sum[j+r];__syncthreads();}
    if(!j)norm[blockIdx.x]=.001/sqrt(sum[0]);
}
extern "C" __global__ void chain(const double* __restrict__ p,const double* __restrict__ grad,double* g,int M,int K,int R){
    int ix=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int l=threadIdx.x%32;
    if(ix>=(M+K)*R)return;
    double t=0;
    if(ix<M*R){
        int i=ix/R,a=ix%R;
        for(int j=l;j<K;j+=32)t+=grad[i*K+j]*p[M*R+j+a*K];
    }else{
        int j=(ix-M*R)%K,a=(ix-M*R)/K;
        for(int i=l;i<M;i+=32)t+=grad[i*K+j]*p[i*R+a];
    }
    for(int d=16;d>0;d>>=1)t+=__shfl_down_sync(0xffffffff,t,d);
    if(l==0)g[ix]=t;
}
extern "C" __global__ void update(double* p, double* first, double* second,const double* g,const double* norm,
      int M,int K,int R,double rate,double corr){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=(M+K)*R)return;
    double x=p[i],v=g[i]+x*norm[i>=M*R];
    double m=first[i]+(1.-.9)*(v-first[i]), w=second[i]*.999+v*v*(1.-.999);
    p[i]=x-rate*m/(sqrt(w)/corr+1.e-8);
    first[i]=m;second[i]=w;
}"""
P = c.c_void_p
I = c.c_int
Z = c.c_size_t
D = c.c_double


def test(s):
    if s != 0:
        raise RuntimeError("CUDA error %d" % s)


class Engine:
    def __init__(self):
        cu = self.cu = c.WinDLL("nvcuda.dll")
        test(cu.cuInit(0))
        dev = I()
        test(cu.cuDeviceGet(c.byref(dev), 0))
        self.ctx = P()
        test(cu.cuCtxCreate_v2(c.byref(self.ctx), 0, dev))
        # Use the installed NVRTC compiler. Never execute arbitrary kernel strings.
        path = os.environ.get("OSCAR_NVRTC")
        if path is None:
            roots = [Path(x) / "nvidia/cuda_nvrtc/bin" for x in sys.path if x]
            path = str(
                next(x / "nvrtc64_120_0.dll" for x in roots if (x / "nvrtc64_120_0.dll").exists())
            )
        dll = Path(path).resolve(strict=True)
        handle = os.add_dll_directory(str(dll.parent))
        os.environ["PATH"] = str(dll.parent) + os.pathsep + os.environ["PATH"]
        self.builtins = c.WinDLL(str(dll.parent / "nvrtc-builtins64_129.dll"))
        nv = c.WinDLL(str(dll))
        prog = P()
        test(nv.nvrtcCreateProgram(c.byref(prog), src.encode(), b"fit.cu", 0, None, None))
        opts = (c.c_char_p * 1)(b"--gpu-architecture=compute_80")
        status = nv.nvrtcCompileProgram(prog, 1, opts)
        if status:
            n = Z()
            nv.nvrtcGetProgramLogSize(prog, c.byref(n))
            log = c.create_string_buffer(n.value)
            nv.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.value)
        n = Z()
        test(nv.nvrtcGetPTXSize(prog, c.byref(n)))
        ptx = c.create_string_buffer(n.value)
        test(nv.nvrtcGetPTX(prog, ptx))
        test(nv.nvrtcDestroyProgram(c.byref(prog)))
        self.module = P()
        test(cu.cuModuleLoadData(c.byref(self.module), ptx))
        self.fn = {}
        for f in ["loss_grad", "penalty", "chain", "update"]:
            t = P()
            test(cu.cuModuleGetFunction(c.byref(t), self.module, f.encode()))
            self.fn[f] = t
        self.buf = []
        for n in [262144, 262144, 128, 262144, 2, 65536, 65536, 65536]:
            b = P()
            test(cu.cuMemAlloc_v2(c.byref(b), Z(n * 8)))
            self.buf.append(b)

    def solve(self, U, V, Y, B, steps):
        M, R = U.shape
        K = V.shape[1]
        N = (M + K) * R
        assert (
            M * K <= 262144
            and K <= 128
            and N <= 65536
            and Y.shape == (M, K)
            and B.size == K
            and V.shape[0] == R
        )
        cu = self.cu
        packed = np.r_[U.flatten(), V.flatten()].astype(np.float64)
        p, obs, bias, grad, norm, first, second, g = self.buf
        for x, ptr in [(packed, p), (Y, obs), (B, bias)]:
            assert x.dtype == np.float64 and x.flags.c_contiguous
            test(cu.cuMemcpyHtoD_v2(ptr, P(x.ctypes.data), Z(x.nbytes)))
        test(cu.cuMemsetD8_v2(first, 0, Z(N * 8)))
        test(cu.cuMemsetD8_v2(second, 0, Z(N * 8)))
        args = I(M), I(K), I(R)
        r = D()
        q = D()
        plan = []
        for f, blocks, params in [
            ("loss_grad", (M * K + 255) // 256, [p, obs, bias, grad, *args]),
            ("penalty", 2, [p, norm, *args]),
            ("chain", (N + 7) // 8, [p, grad, g, *args]),
            ("update", (N + 255) // 256, [p, first, second, g, norm, *args, r, q]),
        ]:
            v = (P * len(params))(*[c.addressof(t) for t in params])
            plan.append((self.fn[f], blocks, 1, 1, 256, 1, 1, 0, None, v, None))
        for i in range(1, steps + 1):
            r.value = 0.035 / (1.0 - 0.9**i)
            q.value = (1.0 - 0.999**i) ** 0.5
            for a in plan:
                test(cu.cuLaunchKernel(*a))
        test(cu.cuMemcpyDtoH_v2(P(packed.ctypes.data), p, Z(packed.nbytes)))
        assert np.isfinite(packed).all()
        return packed[: M * R].reshape(M, R), packed[M * R :].reshape(R, K)


engine = None


def fit(U, V, Y, B, steps):
    global engine
    if engine is None:
        engine = Engine()
    return engine.solve(U, V, Y, B, steps)
