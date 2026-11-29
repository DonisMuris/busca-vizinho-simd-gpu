#pragma once
// Build da GRID no host (CPU, single-thread). A busca fica em common.h.
#include <vector>
#include "common.h"

struct GridHost {
  std::vector<float> x, y, z;  // n + 8 sentinelas
  std::vector<int> perm;
  std::vector<GridSlot> slots;
  GridView v{};  // ponteiros para os vetores acima
  int n = 0, ncells = 0;
};

// ref: so os pontos reais (sem padding). Aborta se a grade passar de 2^21 celulas por eixo.
// prune: ver GridView::prune.
void grid_build(const PointsSoA& ref, float R, int prune, GridHost& g);
