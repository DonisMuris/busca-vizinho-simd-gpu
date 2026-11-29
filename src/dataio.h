#pragma once
#include <string>
#include <vector>
#include "common.h"

struct Cloud {
  std::vector<float> x, y, z;  // com padding
  int n = 0;                   // pontos reais
  PointsSoA view() const { return {x.data(), y.data(), z.data(), int(x.size())}; }
  PointsSoA real() const { return {x.data(), y.data(), z.data(), n}; }
};

// .bin float32 SoA cru: x[N], y[N], z[N]. Le os max_points primeiros (< 0: todos) e completa
// ate multiplo de pad_multiple com PAD_SENTINEL.
bool load_cloud(const std::string& path, long long max_points, int pad_multiple, Cloud& c,
                std::string& err);

struct MetaRow {
  std::string dataset, ref, qry;
  int K = 0;
  long long N = 0, Q = 0;
  double s = 0.0, R = 0.0;
};
// data/bin/meta.csv (gerado por tools/convert.py). Para o bunny, K e ignorado.
bool find_meta(const std::string& path, const std::string& dataset, int K, MetaRow& m,
               std::string& err);

std::string git_commit();  // hash curto (+ "-dirty"); "unknown" se falhar
