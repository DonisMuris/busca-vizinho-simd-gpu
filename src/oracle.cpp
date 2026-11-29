// Oraculo da validacao: forca bruta em double, independente das rungs medidas.
#include <cmath>
#include "rungs.h"

void oracle_nn(const PointsSoA& ref, const PointsSoA& q, double* d2, int* idx) {
#pragma omp parallel for schedule(dynamic, 16)
  for (int j = 0; j < q.n; ++j) {
    const double qx = q.x[j], qy = q.y[j], qz = q.z[j];
    double best = INFINITY;
    int arg = -1;
    for (int i = 0; i < ref.n; ++i) {
      const double dx = ref.x[i] - qx, dy = ref.y[i] - qy, dz = ref.z[i] - qz;
      const double d = dx * dx + dy * dy + dz * dz;
      if (d < best) { best = d; arg = i; }
    }
    d2[j] = best;
    idx[j] = arg;
  }
}
