#pragma once
// Interface das rungs. Structs sempre por const& (ICE do MSVC 19.51 com /openmp; ver docs/PROTOCOLO.md).
#include <string>
#include "common.h"

// CPU: processam as consultas q.x[0 .. q.n).
void bf_scalar(const PointsSoA& ref, const PointsSoA& q, float R2, float* d2, int* idx);
void bf_avx2(const PointsSoA& ref, const PointsSoA& q, float R2, float* d2, int* idx);
void bf_avx2_omp(const PointsSoA& ref, const PointsSoA& q, float R2, float* d2, int* idx);
void grid_scalar(const GridView& g, const PointsSoA& q, float R2, float* d2, int* idx);
void grid_avx2(const GridView& g, const PointsSoA& q, float R2, float* d2, int* idx);
void grid_avx2_omp(const GridView& g, const PointsSoA& q, float R2, float* d2, int* idx);
void kdi_scalar(const KdView& t, const PointsSoA& q, float R2, float* d2, int* idx);
void kdi_avx2(const KdView& t, const PointsSoA& q, float R2, float* d2, int* idx);
void kdi_avx2_omp(const KdView& t, const PointsSoA& q, float R2, float* d2, int* idx);
void kdp_scalar(const KdPView& t, const PointsSoA& q, float R2, float* d2, int* idx);
void kdp_avx2(const KdPView& t, const PointsSoA& q, float R2, float* d2, int* idx);
void kdp_avx2_omp(const KdPView& t, const PointsSoA& q, float R2, float* d2, int* idx);

// Oraculo da validacao: forca bruta em double, sem raio, OpenMP. ref.n = pontos reais.
void oracle_nn(const PointsSoA& ref, const PointsSoA& q, double* d2, int* idx);

// GPU
struct GpuTimes {
  float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
};
struct GpuState;  // opaco
bool gpu_info(std::string& info, std::string& err);
// Buffers pinned/device para qry.n consultas e resultados.
GpuState* gpu_create(const PointsSoA& qry, std::string& err);
// Sobe a estrutura pronta (medido em upload_ms). Uma estrutura por GpuState.
bool gpu_upload_bf(GpuState* g, const PointsSoA& ref, float* upload_ms, std::string& err);
bool gpu_upload_grid(GpuState* g, const GridView& gv, int npts, float* upload_ms, std::string& err);
bool gpu_upload_kdi(GpuState* g, const KdView& kv, float* upload_ms, std::string& err);
// KD-P: os ponteiros dos nos sao relocados no host para o endereco de device (dentro de upload_ms).
bool gpu_upload_kdp(GpuState* g, const KdPView& pv, const KdPNode* nodes, size_t nnodes, int L,
                    float* upload_ms, std::string& err);
// H2D das nq primeiras consultas, kernels em lotes de `batch` consultas, D2H dos resultados.
bool gpu_run(GpuState* g, int nq, float R2, int batch, float* d2, int* idx, GpuTimes& t,
             std::string& err);
void gpu_destroy(GpuState* g);
