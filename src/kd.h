#pragma once
// Build da kd-tree no host (CPU, single-thread). A busca fica em common.h.
#include <vector>
#include "common.h"

struct KdHost {
  std::vector<float> x, y, z;  // KD_LEAF * L
  std::vector<int> perm;
  std::vector<KdNode> nodes;  // L - 1 (minimo 1 elemento)
  KdView v{};
  int n = 0, L = 1, depth = 0;
};

// ref: so os pontos reais (sem padding).
void kd_build(const PointsSoA& ref, KdHost& t);

// KD-P: a mesma arvore com ponteiros, nos em pre-ordem DFS. Usa os arranjos de pontos de `kd`
// (que precisa sobreviver a p).
struct KdPHost {
  std::vector<KdPNode> nodes;  // 2L - 1; nodes[0] = raiz
  KdPView v{};
};
void kdp_build(const KdHost& kd, KdPHost& p);
