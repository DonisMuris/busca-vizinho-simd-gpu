#include "grid.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>

void grid_build(const PointsSoA& ref, float R, int prune, GridHost& g) {
  const int n = ref.n;
  const float* p[3] = {ref.x, ref.y, ref.z};
  float lo[3], hi[3];
  for (int a = 0; a < 3; ++a) {
    lo[a] = INFINITY;
    hi[a] = -INFINITY;
    for (int i = 0; i < n; ++i) {
      lo[a] = std::min(lo[a], p[a][i]);
      hi[a] = std::max(hi[a], p[a][i]);
    }
  }
  // Margem de 2^-10 em h: um vizinho a distancia < R nunca cai a 2 celulas por arredondamento.
  const float h = R * (1.0f + 1.0f / 1024.0f), inv_h = 1.0f / h;
  int dims[3];
  for (int a = 0; a < 3; ++a) {
    dims[a] = int(grid_cellf(hi[a], lo[a], inv_h)) + 1;
    if (dims[a] >= (1 << 21) - 1) {
      std::fprintf(stderr, "grid: %d celulas no eixo %d (limite 2^21)\n", dims[a], a);
      std::exit(6);
    }
  }

  std::vector<std::pair<uint64_t, int>> kv(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const uint32_t c[3] = {uint32_t(grid_cellf(ref.x[i], lo[0], inv_h)),
                           uint32_t(grid_cellf(ref.y[i], lo[1], inv_h)),
                           uint32_t(grid_cellf(ref.z[i], lo[2], inv_h))};
    kv[size_t(i)] = {morton3(c[0], c[1], c[2]), i};
  }
  std::sort(kv.begin(), kv.end());

  g.n = n;
  g.x.assign(size_t(n) + 8, PAD_SENTINEL);
  g.y.assign(size_t(n) + 8, PAD_SENTINEL);
  g.z.assign(size_t(n) + 8, PAD_SENTINEL);
  g.perm.resize(size_t(n));
  int ncells = 0;
  for (int i = 0; i < n; ++i) {
    const int j = kv[size_t(i)].second;
    g.x[size_t(i)] = ref.x[j];
    g.y[size_t(i)] = ref.y[j];
    g.z[size_t(i)] = ref.z[j];
    g.perm[size_t(i)] = j;
    if (i == 0 || kv[size_t(i)].first != kv[size_t(i) - 1].first) ++ncells;
  }

  int log2cap = 1;
  while ((1LL << log2cap) < 2LL * ncells) ++log2cap;
  const uint64_t cap = 1ull << log2cap, mask = cap - 1;
  const int shift = 64 - log2cap;
  g.slots.assign(size_t(cap), GridSlot{GRID_EMPTY, 0u, 0u});
  for (int i = 0; i < n;) {
    const uint64_t key = kv[size_t(i)].first;
    int j = i;
    while (j < n && kv[size_t(j)].first == key) ++j;
    uint64_t s = (key * HASH_MUL) >> shift;
    while (g.slots[size_t(s)].key != GRID_EMPTY) s = (s + 1) & mask;
    g.slots[size_t(s)] = GridSlot{key, uint32_t(i), uint32_t(j - i)};
    i = j;
  }
  g.ncells = ncells;
  g.v = GridView{g.x.data(), g.y.data(), g.z.data(), g.perm.data(), g.slots.data(), mask, shift,
                 dims[0], dims[1], dims[2], lo[0], lo[1], lo[2], inv_h, h, h / 1024.0f, prune};
}
