// Rungs AVX2 e AVX2 + OpenMP (compilado com /arch:AVX2).
#include <immintrin.h>
#include "rungs.h"

// 8 pontos da referencia por iteracao; ref.n e multiplo de 8 (padding com PAD_SENTINEL).
static inline void bf_one_avx2(const PointsSoA& ref, float qx, float qy, float qz, float R2,
                               float* out_d2, int* out_i) {
  const __m256 vqx = _mm256_set1_ps(qx), vqy = _mm256_set1_ps(qy), vqz = _mm256_set1_ps(qz);
  __m256 vbest = _mm256_set1_ps(R2);
  __m256i vbi = _mm256_set1_epi32(-1);
  __m256i vidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  const __m256i v8 = _mm256_set1_epi32(8);
  for (int i = 0; i < ref.n; i += 8) {
    const __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(ref.x + i), vqx);
    const __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(ref.y + i), vqy);
    const __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(ref.z + i), vqz);
    const __m256 d = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
    const __m256 lt = _mm256_cmp_ps(d, vbest, _CMP_LT_OQ);
    vbest = _mm256_blendv_ps(vbest, d, lt);
    vbi = _mm256_blendv_epi8(vbi, vidx, _mm256_castps_si256(lt));
    vidx = _mm256_add_epi32(vidx, v8);
  }
  alignas(32) float b[8];
  alignas(32) int ix[8];
  _mm256_store_ps(b, vbest);
  _mm256_store_si256(reinterpret_cast<__m256i*>(ix), vbi);
  float best = R2;
  int arg = -1;
  for (int k = 0; k < 8; ++k)
    if (ix[k] >= 0 && (b[k] < best || (b[k] == best && ix[k] < arg))) { best = b[k]; arg = ix[k]; }
  *out_d2 = arg >= 0 ? best : INFINITY;
  *out_i = arg;
}

void bf_avx2(const PointsSoA& ref, const PointsSoA& q, float R2, float* d2, int* idx) {
  for (int j = 0; j < q.n; ++j) bf_one_avx2(ref, q.x[j], q.y[j], q.z[j], R2, d2 + j, idx + j);
}

// OpenMP com schedule(dynamic, 256): com static, atividade de fundo em qualquer um dos 12 nucleos logicos
// atrasava a regiao paralela inteira (ate 2x; ver docs/PROTOCOLO.md).
void bf_avx2_omp(const PointsSoA& ref, const PointsSoA& q, float R2, float* d2, int* idx) {
#pragma omp parallel for schedule(dynamic, 256)
  for (int j = 0; j < q.n; ++j) bf_one_avx2(ref, q.x[j], q.y[j], q.z[j], R2, d2 + j, idx + j);
}

// GRID: as 27 celulas como no escalar; os pontos de cada celula em blocos de 8 com mascara
// de faixa (os arranjos ordenados tem 8 sentinelas no fim, entao a leitura alem da celula e segura).
static inline void grid_one_avx2(const GridView& g, float qx, float qy, float qz, float R2,
                                 float* out_d2, int* out_i) {
  const __m256 vqx = _mm256_set1_ps(qx), vqy = _mm256_set1_ps(qy), vqz = _mm256_set1_ps(qz);
  const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  float best = R2;
  int arg = -1;
  int cx, cy, cz;
  if (grid_base(g, qx, qy, qz, cx, cy, cz)) {
    float lo[3], hi[3];
    grid_gaps(g, qx, qy, qz, cx, cy, cz, lo, hi);
    for (int k = 0; k < 27; ++k) {
      int ox, oy, oz;
      grid_offset(k, ox, oy, oz);
      const int x = cx + ox, y = cy + oy, z = cz + oz;
      if (x < 0 || y < 0 || z < 0 || x >= g.nx || y >= g.ny || z >= g.nz) continue;
      if (g.prune && grid_box_d2(ox, oy, oz, lo, hi) >= best) continue;
      uint32_t st, cnt;
      if (!grid_find(g, morton3(uint32_t(x), uint32_t(y), uint32_t(z)), st, cnt)) continue;
      for (uint32_t i = 0; i < cnt; i += 8) {
        const int base = int(st + i);
        const __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(g.x + base), vqx);
        const __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(g.y + base), vqy);
        const __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(g.z + base), vqz);
        const __m256 d = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
        const __m256i in = _mm256_cmpgt_epi32(_mm256_set1_epi32(int(cnt - i)), lane);
        const __m256 lt = _mm256_and_ps(_mm256_cmp_ps(d, _mm256_set1_ps(best), _CMP_LT_OQ),
                                        _mm256_castsi256_ps(in));
        if (_mm256_movemask_ps(lt)) {
          alignas(32) float b[8];
          _mm256_store_ps(b, d);
          const int m = _mm256_movemask_ps(lt);
          for (int l = 0; l < 8; ++l)
            if (((m >> l) & 1) && b[l] < best) { best = b[l]; arg = base + l; }
        }
      }
    }
  }
  *out_d2 = arg >= 0 ? best : INFINITY;
  *out_i = arg >= 0 ? g.perm[arg] : -1;
}

void grid_avx2(const GridView& g, const PointsSoA& q, float R2, float* d2, int* idx) {
  for (int j = 0; j < q.n; ++j) grid_one_avx2(g, q.x[j], q.y[j], q.z[j], R2, d2 + j, idx + j);
}

void grid_avx2_omp(const GridView& g, const PointsSoA& q, float R2, float* d2, int* idx) {
#pragma omp parallel for schedule(dynamic, 256)
  for (int j = 0; j < q.n; ++j) grid_one_avx2(g, q.x[j], q.y[j], q.z[j], R2, d2 + j, idx + j);
}

// KD-I e KD-P: travessia escalar (igual a common.h); cada folha de 8 pontos em uma instrucao
// AVX2. So reduz horizontalmente quando alguma faixa melhora o melhor atual.
static inline void kd_leaf_avx2(const float* x, const float* y, const float* z, int base,
                                __m256 vqx, __m256 vqy, __m256 vqz, float& best, int& arg) {
  const __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(x + base), vqx);
  const __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(y + base), vqy);
  const __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(z + base), vqz);
  const __m256 d = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
  if (_mm256_movemask_ps(_mm256_cmp_ps(d, _mm256_set1_ps(best), _CMP_LT_OQ))) {
    alignas(32) float b[8];
    _mm256_store_ps(b, d);
    for (int k = 0; k < 8; ++k)
      if (b[k] < best) { best = b[k]; arg = base + k; }
  }
}

static inline void kdi_one_avx2(const KdView& t, float qx, float qy, float qz, float R2,
                                float* out_d2, int* out_i) {
  const __m256 vqx = _mm256_set1_ps(qx), vqy = _mm256_set1_ps(qy), vqz = _mm256_set1_ps(qz);
  float best = R2;
  int arg = -1;
  int st_node[KD_STACK];
  float st_d[KD_STACK];
  int sp = 0;
  const int first_leaf = t.L - 1;
  int node = 0;
  for (;;) {
    if (node < first_leaf) {
      const KdNode nd = t.nodes[node];
      const float diff = kd_coord(nd.dim, qx, qy, qz) - nd.split;
      const int left = 2 * node + 1;
      const float d2 = diff * diff;
      if (d2 < best) { st_node[sp] = diff < 0.0f ? left + 1 : left; st_d[sp] = d2; ++sp; }
      node = diff < 0.0f ? left : left + 1;
      continue;
    }
    kd_leaf_avx2(t.x, t.y, t.z, (node - first_leaf) * KD_LEAF, vqx, vqy, vqz, best, arg);
    node = -1;
    while (sp > 0) {
      --sp;
      if (st_d[sp] < best) { node = st_node[sp]; break; }
    }
    if (node < 0) break;
  }
  *out_d2 = arg >= 0 ? best : INFINITY;
  *out_i = arg >= 0 ? t.perm[arg] : -1;
}

void kdi_avx2(const KdView& t, const PointsSoA& q, float R2, float* d2, int* idx) {
  for (int j = 0; j < q.n; ++j) kdi_one_avx2(t, q.x[j], q.y[j], q.z[j], R2, d2 + j, idx + j);
}

void kdi_avx2_omp(const KdView& t, const PointsSoA& q, float R2, float* d2, int* idx) {
#pragma omp parallel for schedule(dynamic, 256)
  for (int j = 0; j < q.n; ++j) kdi_one_avx2(t, q.x[j], q.y[j], q.z[j], R2, d2 + j, idx + j);
}

static inline void kdp_one_avx2(const KdPView& t, float qx, float qy, float qz, float R2,
                                float* out_d2, int* out_i) {
  const __m256 vqx = _mm256_set1_ps(qx), vqy = _mm256_set1_ps(qy), vqz = _mm256_set1_ps(qz);
  float best = R2;
  int arg = -1;
  const KdPNode* st_node[KD_STACK];
  float st_d[KD_STACK];
  int sp = 0;
  const KdPNode* node = t.root;
  for (;;) {
    const KdPNode nd = *node;
    if (nd.dim >= 0) {
      const float diff = kd_coord(nd.dim, qx, qy, qz) - nd.split;
      const float d2 = diff * diff;
      if (d2 < best) { st_node[sp] = diff < 0.0f ? nd.hi : nd.lo; st_d[sp] = d2; ++sp; }
      node = diff < 0.0f ? nd.lo : nd.hi;
      continue;
    }
    kd_leaf_avx2(t.x, t.y, t.z, (-1 - nd.dim) * KD_LEAF, vqx, vqy, vqz, best, arg);
    node = nullptr;
    while (sp > 0) {
      --sp;
      if (st_d[sp] < best) { node = st_node[sp]; break; }
    }
    if (!node) break;
  }
  *out_d2 = arg >= 0 ? best : INFINITY;
  *out_i = arg >= 0 ? t.perm[arg] : -1;
}

void kdp_avx2(const KdPView& t, const PointsSoA& q, float R2, float* d2, int* idx) {
  for (int j = 0; j < q.n; ++j) kdp_one_avx2(t, q.x[j], q.y[j], q.z[j], R2, d2 + j, idx + j);
}

void kdp_avx2_omp(const KdPView& t, const PointsSoA& q, float R2, float* d2, int* idx) {
#pragma omp parallel for schedule(dynamic, 256)
  for (int j = 0; j < q.n; ++j) kdp_one_avx2(t, q.x[j], q.y[j], q.z[j], R2, d2 + j, idx + j);
}
