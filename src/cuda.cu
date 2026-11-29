// Rung CUDA: so kernels, upload e launch (1 thread por consulta; busca em common.h).
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>
#include "rungs.h"

#define CK(call)                                                                           \
  do {                                                                                     \
    cudaError_t e_ = (call);                                                               \
    if (e_ != cudaSuccess) {                                                               \
      err = std::string(#call) + " (" + __FILE__ + ":" + std::to_string(__LINE__) + "): " + \
            cudaGetErrorString(e_);                                                        \
      return false;                                                                        \
    }                                                                                      \
  } while (0)

enum Kind { NONE, BF, GRID, KDI, KDP };

struct GpuState {
  Kind kind = NONE;
  PointsSoA ref{};  // BF (ponteiros de device)
  GridView grid{};  // GRID (ponteiros de device)
  KdView kdi{};     // KD-I (ponteiros de device)
  KdPView kdp{};    // KD-P (ponteiros de device)
  std::vector<void*> dev;  // alocacoes da estrutura
  float *qx = nullptr, *qy = nullptr, *qz = nullptr, *d2 = nullptr;
  int* idx = nullptr;
  int nq = 0;
  float *hqx = nullptr, *hqy = nullptr, *hqz = nullptr, *hd2 = nullptr;  // pinned
  int* hidx = nullptr;
  cudaEvent_t ev[4] = {nullptr, nullptr, nullptr, nullptr};
};

static constexpr int BLOCK = 128;

__global__ void bf_kernel(PointsSoA ref, const float* __restrict__ qx, const float* __restrict__ qy,
                          const float* __restrict__ qz, int q0, int nq, float R2,
                          float* __restrict__ d2, int* __restrict__ idx) {
  const int j = q0 + blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= q0 + nq) return;
  float od;
  int oi;
  bf_query(ref, qx[j], qy[j], qz[j], R2, od, oi);
  d2[j] = od;
  idx[j] = oi;
}

__global__ void grid_kernel(GridView g, const float* __restrict__ qx, const float* __restrict__ qy,
                            const float* __restrict__ qz, int q0, int nq, float R2,
                            float* __restrict__ d2, int* __restrict__ idx) {
  const int j = q0 + blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= q0 + nq) return;
  float od;
  int oi;
  grid_query(g, qx[j], qy[j], qz[j], R2, od, oi);
  d2[j] = od;
  idx[j] = oi;
}

__global__ void kdi_kernel(KdView t, const float* __restrict__ qx, const float* __restrict__ qy,
                           const float* __restrict__ qz, int q0, int nq, float R2,
                           float* __restrict__ d2, int* __restrict__ idx) {
  const int j = q0 + blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= q0 + nq) return;
  float od;
  int oi;
  kdi_query(t, qx[j], qy[j], qz[j], R2, od, oi);
  d2[j] = od;
  idx[j] = oi;
}

__global__ void kdp_kernel(KdPView t, const float* __restrict__ qx, const float* __restrict__ qy,
                           const float* __restrict__ qz, int q0, int nq, float R2,
                           float* __restrict__ d2, int* __restrict__ idx) {
  const int j = q0 + blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= q0 + nq) return;
  float od;
  int oi;
  kdp_query(t, qx[j], qy[j], qz[j], R2, od, oi);
  d2[j] = od;
  idx[j] = oi;
}

bool gpu_info(std::string& info, std::string& err) {
  int dev = 0, rt = 0, drv = 0;
  CK(cudaFree(0));
  CK(cudaGetDevice(&dev));
  cudaDeviceProp p{};
  CK(cudaGetDeviceProperties(&p, dev));
  CK(cudaRuntimeGetVersion(&rt));
  CK(cudaDriverGetVersion(&drv));
  info = std::string(p.name) + ", CC " + std::to_string(p.major) + "." + std::to_string(p.minor) +
         ", " + std::to_string(p.multiProcessorCount) + " SMs, runtime " + std::to_string(rt) +
         ", driver " + std::to_string(drv);
  return true;
}

static bool create_impl(GpuState* g, const PointsSoA& qry, std::string& err) {
  CK(cudaFree(0));
  for (auto& e : g->ev) CK(cudaEventCreate(&e));
  const size_t qb = size_t(qry.n) * sizeof(float);
  CK(cudaMalloc(&g->qx, qb));
  CK(cudaMalloc(&g->qy, qb));
  CK(cudaMalloc(&g->qz, qb));
  CK(cudaMalloc(&g->d2, qb));
  CK(cudaMalloc(&g->idx, size_t(qry.n) * sizeof(int)));
  CK(cudaMallocHost(&g->hqx, qb));
  CK(cudaMallocHost(&g->hqy, qb));
  CK(cudaMallocHost(&g->hqz, qb));
  CK(cudaMallocHost(&g->hd2, qb));
  CK(cudaMallocHost(&g->hidx, size_t(qry.n) * sizeof(int)));
  std::memcpy(g->hqx, qry.x, qb);
  std::memcpy(g->hqy, qry.y, qb);
  std::memcpy(g->hqz, qry.z, qb);
  return true;
}

GpuState* gpu_create(const PointsSoA& qry, std::string& err) {
  auto* g = new GpuState;
  g->nq = qry.n;
  if (!create_impl(g, qry, err)) {
    gpu_destroy(g);
    return nullptr;
  }
  return g;
}

void gpu_destroy(GpuState* g) {
  if (!g) return;
  for (void* p : g->dev) cudaFree(p);
  for (void* p : {(void*)g->qx, (void*)g->qy, (void*)g->qz, (void*)g->d2, (void*)g->idx})
    if (p) cudaFree(p);
  for (void* p : {(void*)g->hqx, (void*)g->hqy, (void*)g->hqz, (void*)g->hd2, (void*)g->hidx})
    if (p) cudaFreeHost(p);
  for (auto e : g->ev)
    if (e) cudaEventDestroy(e);
  delete g;
}

// Aloca no device e copia `bytes` do host (sincrono).
template <class T>
static bool up(GpuState* g, const T* host, size_t count, const T*& out, std::string& err) {
  void* d = nullptr;
  CK(cudaMalloc(&d, count * sizeof(T)));
  g->dev.push_back(d);
  CK(cudaMemcpy(d, host, count * sizeof(T), cudaMemcpyHostToDevice));
  out = static_cast<const T*>(d);
  return true;
}

static bool timed_begin(GpuState* g, std::string& err) {
  CK(cudaEventRecord(g->ev[0]));
  return true;
}

static bool timed_end(GpuState* g, float* ms, std::string& err) {
  CK(cudaEventRecord(g->ev[1]));
  CK(cudaEventSynchronize(g->ev[1]));
  CK(cudaEventElapsedTime(ms, g->ev[0], g->ev[1]));
  return true;
}

bool gpu_upload_bf(GpuState* g, const PointsSoA& ref, float* upload_ms, std::string& err) {
  g->kind = BF;
  g->ref.n = ref.n;
  return timed_begin(g, err) && up(g, ref.x, size_t(ref.n), g->ref.x, err) &&
         up(g, ref.y, size_t(ref.n), g->ref.y, err) && up(g, ref.z, size_t(ref.n), g->ref.z, err) &&
         timed_end(g, upload_ms, err);
}

bool gpu_upload_grid(GpuState* g, const GridView& gv, int npts, float* upload_ms, std::string& err) {
  g->kind = GRID;
  g->grid = gv;  // escalares; ponteiros trocados abaixo
  const size_t np = size_t(npts) + 8, cap = size_t(gv.mask) + 1;
  return timed_begin(g, err) && up(g, gv.x, np, g->grid.x, err) && up(g, gv.y, np, g->grid.y, err) &&
         up(g, gv.z, np, g->grid.z, err) && up(g, gv.perm, size_t(npts), g->grid.perm, err) &&
         up(g, gv.slots, cap, g->grid.slots, err) && timed_end(g, upload_ms, err);
}

bool gpu_upload_kdi(GpuState* g, const KdView& kv, float* upload_ms, std::string& err) {
  g->kind = KDI;
  g->kdi = kv;
  const size_t np = size_t(KD_LEAF) * size_t(kv.L), nn = size_t(kv.L > 1 ? kv.L - 1 : 1);
  return timed_begin(g, err) && up(g, kv.x, np, g->kdi.x, err) && up(g, kv.y, np, g->kdi.y, err) &&
         up(g, kv.z, np, g->kdi.z, err) && up(g, kv.perm, np, g->kdi.perm, err) &&
         up(g, kv.nodes, nn, g->kdi.nodes, err) && timed_end(g, upload_ms, err);
}

// Aloca os nos no device e copia uma versao com os ponteiros relocados (host -> device).
static bool up_kdp_nodes(GpuState* g, const KdPView& pv, const KdPNode* nodes, size_t nn,
                         std::string& err) {
  void* d = nullptr;
  CK(cudaMalloc(&d, nn * sizeof(KdPNode)));
  g->dev.push_back(d);
  const KdPNode* dn = static_cast<const KdPNode*>(d);
  auto reloc = [&](const KdPNode* p) -> const KdPNode* { return p ? dn + (p - nodes) : nullptr; };
  std::vector<KdPNode> tmp(nodes, nodes + nn);
  for (auto& n : tmp) {
    n.lo = reloc(n.lo);
    n.hi = reloc(n.hi);
  }
  CK(cudaMemcpy(d, tmp.data(), nn * sizeof(KdPNode), cudaMemcpyHostToDevice));
  g->kdp.root = reloc(pv.root);
  return true;
}

bool gpu_upload_kdp(GpuState* g, const KdPView& pv, const KdPNode* nodes, size_t nnodes, int L,
                    float* upload_ms, std::string& err) {
  g->kind = KDP;
  g->kdp = pv;
  const size_t np = size_t(KD_LEAF) * size_t(L);
  return timed_begin(g, err) && up(g, pv.x, np, g->kdp.x, err) && up(g, pv.y, np, g->kdp.y, err) &&
         up(g, pv.z, np, g->kdp.z, err) && up(g, pv.perm, np, g->kdp.perm, err) &&
         up_kdp_nodes(g, pv, nodes, nnodes, err) && timed_end(g, upload_ms, err);
}

bool gpu_run(GpuState* g, int nq, float R2, int batch, float* d2, int* idx, GpuTimes& t,
             std::string& err) {
  const size_t qb = size_t(nq) * sizeof(float);
  CK(cudaEventRecord(g->ev[0]));
  CK(cudaMemcpyAsync(g->qx, g->hqx, qb, cudaMemcpyHostToDevice));
  CK(cudaMemcpyAsync(g->qy, g->hqy, qb, cudaMemcpyHostToDevice));
  CK(cudaMemcpyAsync(g->qz, g->hqz, qb, cudaMemcpyHostToDevice));
  CK(cudaEventRecord(g->ev[1]));
  for (int q0 = 0; q0 < nq; q0 += batch) {
    const int n = std::min(batch, nq - q0);
    const int blocks = (n + BLOCK - 1) / BLOCK;
    if (g->kind == BF)
      bf_kernel<<<blocks, BLOCK>>>(g->ref, g->qx, g->qy, g->qz, q0, n, R2, g->d2, g->idx);
    else if (g->kind == GRID)
      grid_kernel<<<blocks, BLOCK>>>(g->grid, g->qx, g->qy, g->qz, q0, n, R2, g->d2, g->idx);
    else if (g->kind == KDI)
      kdi_kernel<<<blocks, BLOCK>>>(g->kdi, g->qx, g->qy, g->qz, q0, n, R2, g->d2, g->idx);
    else if (g->kind == KDP)
      kdp_kernel<<<blocks, BLOCK>>>(g->kdp, g->qx, g->qy, g->qz, q0, n, R2, g->d2, g->idx);
    else {
      err = "gpu_run sem estrutura";
      return false;
    }
    CK(cudaGetLastError());
  }
  CK(cudaEventRecord(g->ev[2]));
  CK(cudaMemcpyAsync(g->hd2, g->d2, qb, cudaMemcpyDeviceToHost));
  CK(cudaMemcpyAsync(g->hidx, g->idx, size_t(nq) * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaEventRecord(g->ev[3]));
  CK(cudaEventSynchronize(g->ev[3]));
  CK(cudaEventElapsedTime(&t.h2d_ms, g->ev[0], g->ev[1]));
  CK(cudaEventElapsedTime(&t.kernel_ms, g->ev[1], g->ev[2]));
  CK(cudaEventElapsedTime(&t.d2h_ms, g->ev[2], g->ev[3]));
  std::memcpy(d2, g->hd2, qb);
  std::memcpy(idx, g->hidx, size_t(nq) * sizeof(int));
  return true;
}
