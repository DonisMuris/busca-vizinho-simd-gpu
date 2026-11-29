// Rung escalar: sem auto-vetorizacao (NO_VECTOR em common.h; conferir com /Qvec-report:2).
#include "rungs.h"

void bf_scalar(const PointsSoA& ref, const PointsSoA& q, float R2, float* d2, int* idx) {
  for (int j = 0; j < q.n; ++j) bf_query(ref, q.x[j], q.y[j], q.z[j], R2, d2[j], idx[j]);
}

void grid_scalar(const GridView& g, const PointsSoA& q, float R2, float* d2, int* idx) {
  for (int j = 0; j < q.n; ++j) grid_query(g, q.x[j], q.y[j], q.z[j], R2, d2[j], idx[j]);
}

void kdi_scalar(const KdView& t, const PointsSoA& q, float R2, float* d2, int* idx) {
  for (int j = 0; j < q.n; ++j) kdi_query(t, q.x[j], q.y[j], q.z[j], R2, d2[j], idx[j]);
}

void kdp_scalar(const KdPView& t, const PointsSoA& q, float R2, float* d2, int* idx) {
  for (int j = 0; j < q.n; ++j) kdp_query(t, q.x[j], q.y[j], q.z[j], R2, d2[j], idx[j]);
}
