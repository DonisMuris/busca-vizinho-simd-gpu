#pragma once
// Busca por consulta, compartilhada por CPU (escalar) e GPU (1 thread por consulta).
// Tudo HD + static inline: o mesmo header entra em TUs com /arch diferentes (evita ODR).
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

#if defined(_MSC_VER) && !defined(__CUDACC__)
#define NO_VECTOR __pragma(loop(no_vector))
#else
#define NO_VECTOR
#endif

constexpr float PAD_SENTINEL = 1e18f;  // finito: 1e18^2 = 1e36 < FLT_MAX

// SoA float32. Na referencia, n inclui o padding (multiplo de 8, PAD_SENTINEL).
struct PointsSoA {
  const float* x;
  const float* y;
  const float* z;
  int n;
};

HD static inline float dist2(float ax, float ay, float az, float bx, float by, float bz) {
  const float dx = ax - bx, dy = ay - by, dz = az - bz;
  return dx * dx + dy * dy + dz * dz;
}

// Semantica comum a todas as estruturas: 1-NN exato dentro do raio R, i.e. minimo de d2
// sobre {i : d2 < R2}; se vazio, idx = -1 e d2 = INFINITY. idx e sempre o indice original.
// Empate: no BF, menor indice; nas demais, qualquer (a validacao e por distancia).
HD static inline void bf_query(const PointsSoA& ref, float qx, float qy, float qz, float R2,
                               float& out_d2, int& out_i) {
  float best = R2;
  int arg = -1;
  NO_VECTOR
  for (int i = 0; i < ref.n; ++i) {
    const float d = dist2(ref.x[i], ref.y[i], ref.z[i], qx, qy, qz);
    if (d < best) { best = d; arg = i; }
  }
  out_d2 = arg >= 0 ? best : INFINITY;
  out_i = arg;
}

// ---------------------------------------------------------------------------------------------
// GRID: celula h = R (1 + 2^-10), 27 celulas; pontos ordenados pelo Morton da celula (21 bits
// por eixo); hash com enderecamento aberto e sondagem linear (Fibonacci hashing).
constexpr uint64_t GRID_EMPTY = ~0ull;
constexpr uint64_t HASH_MUL = 0x9E3779B97F4A7C15ull;

struct alignas(16) GridSlot {
  uint64_t key;    // Morton da celula; GRID_EMPTY = livre
  uint32_t start;  // primeiro ponto da celula no arranjo ordenado
  uint32_t count;
};

struct GridView {
  const float* x;  // pontos ordenados pelo Morton da celula, + 8 sentinelas no fim
  const float* y;
  const float* z;
  const int* perm;  // indice original de cada ponto ordenado
  const GridSlot* slots;
  uint64_t mask;  // capacidade - 1 (potencia de 2)
  int shift;      // 64 - log2(capacidade)
  int nx, ny, nz; // celulas por eixo
  float ox, oy, oz, inv_h;
  float h, margin;  // lado da celula; folga da poda (h / 1024, cobre o arredondamento do floor)
  int prune;        // 1: celula da consulta primeiro e poda das vizinhas pela caixa; 0: varre as 27
};

HD static inline uint64_t part1by2(uint32_t v) {
  uint64_t x = v & 0x1fffffu;
  x = (x | x << 32) & 0x1f00000000ffffull;
  x = (x | x << 16) & 0x1f0000ff0000ffull;
  x = (x | x << 8) & 0x100f00f00f00f00full;
  x = (x | x << 4) & 0x10c30c30c30c30c3ull;
  x = (x | x << 2) & 0x1249249249249249ull;
  return x;
}

HD static inline uint64_t morton3(uint32_t x, uint32_t y, uint32_t z) {
  return part1by2(x) | (part1by2(y) << 1) | (part1by2(z) << 2);
}

// Coordenada de celula em float (o build usa a mesma expressao: atribuicao consistente).
HD static inline float grid_cellf(float p, float o, float inv_h) { return floorf((p - o) * inv_h); }

// Procura a celula `key`; devolve false se vazia.
HD static inline bool grid_find(const GridView& g, uint64_t key, uint32_t& start, uint32_t& count) {
  uint64_t s = (key * HASH_MUL) >> g.shift;
  for (;;) {
    const GridSlot sl = g.slots[s];
    if (sl.key == key) { start = sl.start; count = sl.count; return true; }
    if (sl.key == GRID_EMPTY) return false;
    s = (s + 1) & g.mask;
  }
}

// Celula base da consulta; false se a vizinhanca 3x3x3 inteira cai fora da grade.
HD static inline bool grid_base(const GridView& g, float qx, float qy, float qz, int& cx, int& cy,
                                int& cz) {
  const float fx = grid_cellf(qx, g.ox, g.inv_h), fy = grid_cellf(qy, g.oy, g.inv_h),
              fz = grid_cellf(qz, g.oz, g.inv_h);
  if (fx < -1.0f || fy < -1.0f || fz < -1.0f || fx > float(g.nx) || fy > float(g.ny) ||
      fz > float(g.nz))
    return false;
  cx = int(fx);
  cy = int(fy);
  cz = int(fz);
  return true;
}

// Distancias (com folga, >= 0) da consulta as faces inferior e superior da sua celula.
HD static inline void grid_gaps(const GridView& g, float qx, float qy, float qz, int cx, int cy,
                                int cz, float lo[3], float hi[3]) {
  const float r[3] = {qx - (g.ox + float(cx) * g.h), qy - (g.oy + float(cy) * g.h),
                      qz - (g.oz + float(cz) * g.h)};
  for (int a = 0; a < 3; ++a) {
    lo[a] = fmaxf(r[a] - g.margin, 0.0f);
    hi[a] = fmaxf(g.h - r[a] - g.margin, 0.0f);
  }
}

// k = 0..26 percorre a vizinhanca comecando pela celula central (k = 13).
HD static inline void grid_offset(int k, int& dx, int& dy, int& dz) {
  const int kk = (k + 13) % 27;
  dx = kk % 3 - 1;
  dy = (kk / 3) % 3 - 1;
  dz = kk / 9 - 1;
}

// Cota inferior de d2 ate a celula vizinha (dx, dy, dz).
HD static inline float grid_box_d2(int dx, int dy, int dz, const float lo[3], const float hi[3]) {
  const float bx = dx < 0 ? lo[0] : (dx > 0 ? hi[0] : 0.0f);
  const float by = dy < 0 ? lo[1] : (dy > 0 ? hi[1] : 0.0f);
  const float bz = dz < 0 ? lo[2] : (dz > 0 ? hi[2] : 0.0f);
  return bx * bx + by * by + bz * bz;
}

HD static inline void grid_query(const GridView& g, float qx, float qy, float qz, float R2,
                                 float& out_d2, int& out_i) {
  float best = R2;
  int arg = -1;
  int cx, cy, cz;
  if (grid_base(g, qx, qy, qz, cx, cy, cz)) {
    float lo[3], hi[3];
    grid_gaps(g, qx, qy, qz, cx, cy, cz, lo, hi);
    for (int k = 0; k < 27; ++k) {
      int dx, dy, dz;
      grid_offset(k, dx, dy, dz);
      const int x = cx + dx, y = cy + dy, z = cz + dz;
      if (x < 0 || y < 0 || z < 0 || x >= g.nx || y >= g.ny || z >= g.nz) continue;
      if (g.prune && grid_box_d2(dx, dy, dz, lo, hi) >= best) continue;
      uint32_t st, cnt;
      if (!grid_find(g, morton3(uint32_t(x), uint32_t(y), uint32_t(z)), st, cnt)) continue;
      NO_VECTOR
      for (uint32_t i = st; i < st + cnt; ++i) {
        const float d = dist2(g.x[i], g.y[i], g.z[i], qx, qy, qz);
        if (d < best) { best = d; arg = int(i); }
      }
    }
  }
  out_d2 = arg >= 0 ? best : INFINITY;
  out_i = arg >= 0 ? g.perm[arg] : -1;
}

// ---------------------------------------------------------------------------------------------
// KD-I: arvore completa (L = 2^D folhas), corte na mediana do eixo de maior extensao, folhas de
// 8 pontos com padding, nos internos em heap implicito (filhos 2i+1, 2i+2), travessia com pilha.
constexpr int KD_LEAF = 8;
constexpr int KD_STACK = 32;  // >= profundidade + 1 (conferido no build)

struct alignas(8) KdNode {
  float split;
  int dim;
};

struct KdView {
  const float* x;  // KD_LEAF * L pontos; folha j em [8j, 8j + 8); padding = PAD_SENTINEL
  const float* y;
  const float* z;
  const int* perm;      // indice original (-1 no padding)
  const KdNode* nodes;  // L - 1 nos internos
  int L;                // folhas (potencia de 2)
};

HD static inline float kd_coord(int dim, float qx, float qy, float qz) {
  return dim == 0 ? qx : (dim == 1 ? qy : qz);
}

// Folha de 8 pontos em [base, base + 8): igual na KD-I e na KD-P (so o layout dos nos muda).
HD static inline void kd_leaf_scan(const float* x, const float* y, const float* z, int base,
                                   float qx, float qy, float qz, float& best, int& arg) {
  NO_VECTOR
  for (int i = base; i < base + KD_LEAF; ++i) {
    const float d = dist2(x[i], y[i], z[i], qx, qy, qz);
    if (d < best) { best = d; arg = i; }
  }
}

HD static inline void kdi_query(const KdView& t, float qx, float qy, float qz, float R2,
                                float& out_d2, int& out_i) {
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
    kd_leaf_scan(t.x, t.y, t.z, (node - first_leaf) * KD_LEAF, qx, qy, qz, best, arg);
    node = -1;
    while (sp > 0) {
      --sp;
      if (st_d[sp] < best) { node = st_node[sp]; break; }
    }
    if (node < 0) break;
  }
  out_d2 = arg >= 0 ? best : INFINITY;
  out_i = arg >= 0 ? t.perm[arg] : -1;
}

// ---------------------------------------------------------------------------------------------
// KD-P: a MESMA arvore da KD-I (mesmos cortes, folhas e arranjos de pontos), com nos ligados por
// ponteiro e alocados em pre-ordem DFS (filho `lo` logo apos o pai). Folhas tambem sao nos:
// 2L - 1 nos de 24 B (KD-I: L - 1 nos de 8 B e folha por aritmetica de indice).
struct alignas(8) KdPNode {
  const KdPNode* lo;  // coordenada < split
  const KdPNode* hi;
  float split;
  int dim;  // 0..2: no interno; folha j: -1 - j (pontos em [8j, 8j + 8))
};
static_assert(sizeof(KdPNode) == 24, "KdPNode deve ter 24 B");

struct KdPView {
  const float* x;  // os mesmos arranjos da KD-I
  const float* y;
  const float* z;
  const int* perm;
  const KdPNode* root;
};

HD static inline void kdp_query(const KdPView& t, float qx, float qy, float qz, float R2,
                                float& out_d2, int& out_i) {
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
    kd_leaf_scan(t.x, t.y, t.z, (-1 - nd.dim) * KD_LEAF, qx, qy, qz, best, arg);
    node = nullptr;
    while (sp > 0) {
      --sp;
      if (st_d[sp] < best) { node = st_node[sp]; break; }
    }
    if (!node) break;
  }
  out_d2 = arg >= 0 ? best : INFINITY;
  out_i = arg >= 0 ? t.perm[arg] : -1;
}
