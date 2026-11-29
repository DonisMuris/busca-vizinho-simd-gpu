#include "kd.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {

struct Builder {
  const float* p[3];
  std::vector<int> idx;
  KdHost* t;

  void build(int node, int lo, int hi) {
    const int first_leaf = t->L - 1;
    if (node >= first_leaf) {
      const int base = (node - first_leaf) * KD_LEAF;
      if (hi - lo > KD_LEAF) {
        std::fprintf(stderr, "kd: folha com %d pontos\n", hi - lo);
        std::exit(6);
      }
      for (int k = lo; k < hi; ++k) {
        const int j = idx[size_t(k)];
        const size_t s = size_t(base + (k - lo));
        t->x[s] = p[0][j];
        t->y[s] = p[1][j];
        t->z[s] = p[2][j];
        t->perm[s] = j;
      }
      return;
    }
    int dim = 0;
    float best_ext = -1.0f;
    for (int a = 0; a < 3; ++a) {
      float lo_v = INFINITY, hi_v = -INFINITY;
      for (int k = lo; k < hi; ++k) {
        const float v = p[a][idx[size_t(k)]];
        lo_v = std::min(lo_v, v);
        hi_v = std::max(hi_v, v);
      }
      if (hi > lo && hi_v - lo_v > best_ext) { best_ext = hi_v - lo_v; dim = a; }
    }
    const int mid = lo + (hi - lo + 1) / 2;
    const float* c = p[dim];
    float split = 0.0f;
    if (mid < hi) {
      std::nth_element(idx.begin() + lo, idx.begin() + mid, idx.begin() + hi,
                       [c](int a, int b) { return c[a] < c[b]; });
      split = c[idx[size_t(mid)]];
    } else if (hi > lo) {
      split = INFINITY;  // tudo a esquerda
    }
    t->nodes[size_t(node)] = KdNode{split, dim};
    build(2 * node + 1, lo, mid);
    build(2 * node + 2, mid, hi);
  }
};

}  // namespace

void kd_build(const PointsSoA& ref, KdHost& t) {
  const int n = ref.n;
  t.n = n;
  t.L = 1;
  t.depth = 0;
  while (KD_LEAF * (long long)t.L < n) { t.L *= 2; ++t.depth; }
  if (t.depth + 1 > KD_STACK) {
    std::fprintf(stderr, "kd: profundidade %d excede a pilha\n", t.depth);
    std::exit(6);
  }
  const size_t np = size_t(KD_LEAF) * size_t(t.L);
  t.x.assign(np, PAD_SENTINEL);
  t.y.assign(np, PAD_SENTINEL);
  t.z.assign(np, PAD_SENTINEL);
  t.perm.assign(np, -1);
  t.nodes.assign(size_t(std::max(t.L - 1, 1)), KdNode{0.0f, 0});
  Builder b{{ref.x, ref.y, ref.z}, std::vector<int>(static_cast<size_t>(n)), &t};
  for (int i = 0; i < n; ++i) b.idx[size_t(i)] = i;
  b.build(0, 0, n);
  t.v = KdView{t.x.data(), t.y.data(), t.z.data(), t.perm.data(), t.nodes.data(), t.L};
}

namespace {

// Converte o heap implicito (indice h) em nos com ponteiro, alocados em pre-ordem DFS.
struct PtrBuilder {
  const KdHost* kd;
  KdPHost* p;
  size_t next = 0;

  KdPNode* build(int h) {
    KdPNode* me = &p->nodes[next++];
    const int first_leaf = kd->L - 1;
    if (h >= first_leaf) {
      *me = KdPNode{nullptr, nullptr, 0.0f, -1 - (h - first_leaf)};
      return me;
    }
    const KdNode nd = kd->nodes[size_t(h)];
    const KdPNode* lo = build(2 * h + 1);
    const KdPNode* hi = build(2 * h + 2);
    *me = KdPNode{lo, hi, nd.split, nd.dim};
    return me;
  }
};

}  // namespace

void kdp_build(const KdHost& kd, KdPHost& p) {
  const size_t nn = 2 * size_t(kd.L) - 1;
  p.nodes.assign(nn, KdPNode{nullptr, nullptr, 0.0f, 0});  // sem realocacao depois: ponteiros estaveis
  PtrBuilder b{&kd, &p};
  b.build(0);
  if (b.next != nn) {
    std::fprintf(stderr, "kdp: %zu nos alocados, esperado %zu\n", b.next, nn);
    std::exit(6);
  }
  p.v = KdPView{kd.x.data(), kd.y.data(), kd.z.data(), kd.perm.data(), p.nodes.data()};
}
