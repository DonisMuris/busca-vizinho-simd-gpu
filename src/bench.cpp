// bench: mede 1-NN dentro do raio R para (estrutura, rung, dataset, N), com validacao previa.
// Uma linha de CSV por repeticao (append + flush); retoma pulando reps ja presentes.
#include <io.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include "dataio.h"
#include "grid.h"
#include "kd.h"
#include "rungs.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static const char* CSV_HEADER =
    "struct,rung,dataset,N,Q,R,order,session,rep,R_factor,ns_per_query,total_ms,kernel_ms,"
    "h2d_ms,d2h_ms,build_ms,upload_ms,hits,threads,batch,commit,host,timestamp";

// As consultas ficam sempre na ordem embaralhada gerada pelo convert.py; a coluna `order` do CSV
// existe para comparar outras ordens no futuro.
static const char* ORDER = "shuffled";

struct Args {
  std::string structure = "bf", rung = "scalar", dataset = "lucy";
  int K = 20;
  long long Q = -1;
  double R_factor = 3.0;
  int session = 1, reps = -1, warmup = 3, validate_q = 4096, threads = 0;
  double budget_s = 20.0;
  bool validate_only = false;
  std::string data_dir = "data/bin", cache_dir = "data/cache", csv = "results/csv/bench.csv";
};

static void usage() {
  std::printf(
      "uso: bench [opcoes]\n"
      "  --struct bf|grid|grid27|kdi|kdp   estrutura (grid27: GRID sem poda; kdp: KD-I com ponteiros)\n"
      "  --rung scalar|avx2|omp|cuda\n"
      "  --dataset lucy|bunny   --K k (lucy: N = 2^k)\n"
      "  --Q q                  consultas (padrao: 2^20; bf na CPU: 2^14); reduzido p/ caber no orcamento\n"
      "  --R-factor f           R = f * s(N) (padrao 3)\n"
      "  --session s --reps r --warmup w (padrao: 1, 10 CPU / 30 GPU, 3)\n"
      "  --budget-s t           orcamento por repeticao (padrao 20 s)\n"
      "  --validate-q v         consultas validadas contra o oraculo (padrao 4096)\n"
      "  --threads t            threads OpenMP (padrao: todas)\n"
      "  --validate-only        so valida contra o oraculo (nao mede nem grava CSV)\n"
      "  --csv arq --data-dir d --cache-dir d\n");
}

static bool parse(int argc, char** argv, Args& a) {
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "faltou valor para %s\n", k.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (k == "--struct") a.structure = val();
    else if (k == "--rung") a.rung = val();
    else if (k == "--dataset") a.dataset = val();
    else if (k == "--K") a.K = std::stoi(val());
    else if (k == "--Q") a.Q = std::stoll(val());
    else if (k == "--R-factor") a.R_factor = std::stod(val());
    else if (k == "--session") a.session = std::stoi(val());
    else if (k == "--reps") a.reps = std::stoi(val());
    else if (k == "--warmup") a.warmup = std::stoi(val());
    else if (k == "--budget-s") a.budget_s = std::stod(val());
    else if (k == "--validate-q") a.validate_q = std::stoi(val());
    else if (k == "--threads") a.threads = std::stoi(val());
    else if (k == "--csv") a.csv = val();
    else if (k == "--data-dir") a.data_dir = val();
    else if (k == "--cache-dir") a.cache_dir = val();
    else if (k == "--validate-only") a.validate_only = true;
    else if (k == "-h" || k == "--help") { usage(); std::exit(0); }
    else { std::fprintf(stderr, "opcao desconhecida: %s\n", k.c_str()); return false; }
  }
  auto in = [](const std::string& v, std::initializer_list<const char*> ok) {
    for (auto o : ok) if (v == o) return true;
    return false;
  };
  if (!in(a.structure, {"bf", "grid", "grid27", "kdi", "kdp"})) { std::fprintf(stderr, "--struct invalido\n"); return false; }
  if (!in(a.rung, {"scalar", "avx2", "omp", "cuda"})) { std::fprintf(stderr, "--rung invalido\n"); return false; }
  if (!in(a.dataset, {"lucy", "bunny"})) { std::fprintf(stderr, "--dataset invalido\n"); return false; }
  if (a.warmup < 1) { std::fprintf(stderr, "--warmup >= 1 (o 1o valida)\n"); return false; }
  return true;
}

static std::string fmt(const char* f, double v) {
  char b[64];
  std::snprintf(b, sizeof b, f, v);
  return b;
}

static std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, sep)) out.push_back(tok);
  return out;
}

// Linhas de dados do CSV; descarta (trunca) a ultima linha se estiver incompleta.
static std::vector<std::vector<std::string>> csv_rows(const std::string& path) {
  std::vector<std::vector<std::string>> rows;
  if (!fs::exists(path)) return rows;
  std::string s;
  {
    std::ifstream f(path, std::ios::binary);
    s.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  }
  const size_t last = s.rfind('\n');
  const size_t keep = last == std::string::npos ? 0 : last + 1;
  if (keep != s.size()) {
    std::fprintf(stderr, "aviso: descartando linha incompleta no fim de %s\n", path.c_str());
    s.resize(keep);
    fs::resize_file(path, keep);
  }
  bool header = true;
  for (auto& ln : split(s, '\n')) {
    if (header) { header = false; continue; }
    if (!ln.empty() && ln.back() == '\r') ln.pop_back();
    if (!ln.empty()) rows.push_back(split(ln, ','));
  }
  return rows;
}

static std::string now_iso() {
  std::time_t t = std::time(nullptr);
  std::tm tm{};
  localtime_s(&tm, &t);
  char b[32];
  std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%S", &tm);
  return b;
}

// Oraculo (double, sem raio) das vq primeiras consultas, com cache em disco.
static bool oracle(const Args& a, const MetaRow& m, const Cloud& ref, const Cloud& qry, int vq,
                   std::vector<double>& od2, std::vector<int>& oidx) {
  od2.resize(vq);
  oidx.resize(vq);
  fs::create_directories(a.cache_dir);
  const std::string path = a.cache_dir + "/oracle_" + m.dataset + "_K" + std::to_string(m.K) + "_v" +
                           std::to_string(vq) + ".bin";
  {
    std::ifstream f(path, std::ios::binary);
    if (f) {
      f.read(reinterpret_cast<char*>(od2.data()), vq * sizeof(double));
      f.read(reinterpret_cast<char*>(oidx.data()), vq * sizeof(int));
      if (f) return true;
    }
  }
  const auto t0 = Clock::now();
  PointsSoA q = qry.view();
  q.n = vq;
  oracle_nn(ref.real(), q, od2.data(), oidx.data());
  std::printf("oraculo: %d consultas em %.1f s\n", vq,
              std::chrono::duration<double>(Clock::now() - t0).count());
  const std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp, std::ios::binary);
    f.write(reinterpret_cast<const char*>(od2.data()), vq * sizeof(double));
    f.write(reinterpret_cast<const char*>(oidx.data()), vq * sizeof(int));
    if (!f) return false;
  }
  fs::rename(tmp, path);
  return true;
}

// Validacao por distancia (nao por indice), tolerancia relativa 1e-5. Na faixa de
// tolerancia em torno de R, achar ou nao achar sao ambos aceitos.
static bool validate(const std::vector<double>& od2, const std::vector<int>& oidx, const float* d2,
                     const int* idx, int vq, double R2, int nref) {
  const double tol = 1e-5;
  int bad = 0, hits = 0;
  double worst = 0.0;
  for (int j = 0; j < vq; ++j) {
    const double o = od2[j];
    const bool must_find = o < R2 * (1 - tol), must_miss = o > R2 * (1 + tol);
    bool ok = true;
    if (idx[j] >= 0) {
      ++hits;
      const double rel = std::fabs(double(d2[j]) - o) / std::max(o, 1e-12 * R2);
      worst = std::max(worst, rel);
      if (idx[j] >= nref || rel > tol || must_miss) ok = false;
    } else if (must_find) {
      ok = false;
    }
    if (!ok && ++bad <= 5)
      std::fprintf(stderr, "  falha q=%d: idx=%d d2=%.9g | oraculo idx=%d d2=%.9g (R2=%.9g)\n", j,
                   idx[j], d2[j], oidx[j], o, R2);
  }
  std::printf("validacao: %d consultas, %d com vizinho em R, erro rel max %.2e, falhas %d -> %s\n",
              vq, hits, worst, bad, bad ? "FALHOU" : "OK");
  return bad == 0;
}

int main(int argc, char** argv) {
  Args a;
  if (!parse(argc, argv, a)) { usage(); return 2; }
  std::string err;
  MetaRow m;
  if (!find_meta(a.data_dir + "/meta.csv", a.dataset, a.K, m, err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  const bool gpu = a.rung == "cuda";
  const double R = a.R_factor * m.s;
  const float R2 = float(R * R);
  long long Q = a.Q > 0 ? a.Q : (!gpu && a.structure == "bf" ? (1LL << 14) : (1LL << 20));
  Q = std::min(Q, m.Q);
  const int reps = a.reps > 0 ? a.reps : (gpu ? 30 : 10);
  const std::string Rs = fmt("%.9g", R), Ns = std::to_string(m.N);

  // Retomada: reps ja presentes para esta configuracao (o Q escolhido na 1a vez vale).
  long long Q_prev = -1;
  std::set<int> done;
  const auto rows = a.validate_only ? std::vector<std::vector<std::string>>{} : csv_rows(a.csv);
  for (const auto& r : rows) {
    if (r.size() < 9) continue;
    if (r[0] == a.structure && r[1] == a.rung && r[2] == a.dataset && r[3] == Ns && r[5] == Rs &&
        r[6] == ORDER && r[7] == std::to_string(a.session)) {
      Q_prev = std::stoll(r[4]);
      const int rep = std::stoi(r[8]);
      if (rep >= 0 && rep < reps) done.insert(rep);
    }
  }
  std::printf("bench: %s/%s %s N=%s R=%s (%.2f s) session=%d\n", a.structure.c_str(),
              a.rung.c_str(), a.dataset.c_str(), Ns.c_str(), Rs.c_str(), a.R_factor, a.session);
  if (int(done.size()) >= reps) {
    std::printf("nada a fazer: %d reps ja no CSV\n", reps);
    return 0;
  }
  if (Q_prev > 0) Q = Q_prev;

  Cloud ref, qry;
  if (!load_cloud(a.data_dir + "/" + m.ref, -1, 8, ref, err) ||
      !load_cloud(a.data_dir + "/" + m.qry, Q, 1, qry, err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  if (a.threads > 0) omp_set_num_threads(a.threads);
  const int threads = a.rung == "omp" ? omp_get_max_threads() : 1;

  // Build da estrutura: CPU, single-thread, medido a parte (bf: nada a construir).
  double build_ms = 0.0;
  GridHost grid;
  const bool is_grid = a.structure == "grid" || a.structure == "grid27";
  if (is_grid) {
    const auto t0 = Clock::now();
    grid_build(ref.real(), float(R), a.structure == "grid" ? 1 : 0, grid);
    build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::printf("grid: %d celulas nao vazias (%d x %d x %d), capacidade %llu, %.2f pontos/celula, build %.1f ms\n",
                grid.ncells, grid.v.nx, grid.v.ny, grid.v.nz, (unsigned long long)(grid.v.mask + 1),
                double(grid.n) / grid.ncells, build_ms);
  }
  KdHost kd;
  KdPHost kdp;
  if (a.structure == "kdi" || a.structure == "kdp") {
    // KD-P: build da KD-I + conversao para ponteiros, medidos juntos.
    const auto t0 = Clock::now();
    kd_build(ref.real(), kd);
    const auto t1 = Clock::now();
    if (a.structure == "kdp") kdp_build(kd, kdp);
    build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::printf("kd: %d folhas de %d (profundidade %d), %.2f pontos/folha, build %.1f ms\n", kd.L,
                KD_LEAF, kd.depth, double(kd.n) / kd.L, build_ms);
    if (a.structure == "kdp")
      std::printf("kdp: %zu nos de %zu B em DFS, conversao %.1f ms\n", kdp.nodes.size(),
                  sizeof(KdPNode), std::chrono::duration<double, std::milli>(Clock::now() - t1).count());
  }

  GpuState* g = nullptr;
  float upload_ms = 0.0f;
  int batch = 0;
  if (gpu) {
    std::string info;
    if (!gpu_info(info, err)) { std::fprintf(stderr, "CUDA: %s\n", err.c_str()); return 4; }
    std::printf("GPU: %s\n", info.c_str());
    g = gpu_create(qry.view(), err);
    bool ok = g != nullptr;
    if (ok && a.structure == "bf") ok = gpu_upload_bf(g, ref.view(), &upload_ms, err);
    else if (ok && is_grid) ok = gpu_upload_grid(g, grid.v, grid.n, &upload_ms, err);
    else if (ok && a.structure == "kdi") ok = gpu_upload_kdi(g, kd.v, &upload_ms, err);
    else if (ok && a.structure == "kdp")
      ok = gpu_upload_kdp(g, kdp.v, kdp.nodes.data(), kdp.nodes.size(), kd.L, &upload_ms, err);
    if (!ok) { std::fprintf(stderr, "CUDA: %s\n", err.c_str()); return 4; }
  }

  enum { S_BF, S_GRID, S_KDI, S_KDP } const st =
      a.structure == "bf" ? S_BF : (is_grid ? S_GRID : (a.structure == "kdi" ? S_KDI : S_KDP));
  auto run = [&](int nq, float* d2, int* idx, GpuTimes& t) -> double {
    PointsSoA qv = qry.view();
    qv.n = nq;
    const PointsSoA rv = ref.view();
    const auto t0 = Clock::now();
    if (a.rung == "scalar") {
      if (st == S_BF) bf_scalar(rv, qv, R2, d2, idx);
      else if (st == S_GRID) grid_scalar(grid.v, qv, R2, d2, idx);
      else if (st == S_KDI) kdi_scalar(kd.v, qv, R2, d2, idx);
      else kdp_scalar(kdp.v, qv, R2, d2, idx);
    } else if (a.rung == "avx2") {
      if (st == S_BF) bf_avx2(rv, qv, R2, d2, idx);
      else if (st == S_GRID) grid_avx2(grid.v, qv, R2, d2, idx);
      else if (st == S_KDI) kdi_avx2(kd.v, qv, R2, d2, idx);
      else kdp_avx2(kdp.v, qv, R2, d2, idx);
    } else if (a.rung == "omp") {
      if (st == S_BF) bf_avx2_omp(rv, qv, R2, d2, idx);
      else if (st == S_GRID) grid_avx2_omp(grid.v, qv, R2, d2, idx);
      else if (st == S_KDI) kdi_avx2_omp(kd.v, qv, R2, d2, idx);
      else kdp_avx2_omp(kdp.v, qv, R2, d2, idx);
    } else if (!gpu_run(g, nq, R2, batch, d2, idx, t, err)) {
      std::fprintf(stderr, "CUDA: %s\n", err.c_str());
      std::exit(4);
    }
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  };

  std::vector<float> d2(static_cast<size_t>(Q));
  std::vector<int> idx(static_cast<size_t>(Q));
  GpuTimes t;

  // Calibracao: custo por consulta -> lote da GPU (< 0,5 s por launch, com folga 2x) e Q no orcamento.
  const int qcal = int(std::min<long long>(Q, gpu ? 4096 : 1024));
  if (gpu) batch = qcal;
  double cal_ms = run(qcal, d2.data(), idx.data(), t);
  if (gpu) cal_ms = (run(qcal, d2.data(), idx.data(), t), t.kernel_ms);
  const double per_q_ms = cal_ms / qcal;
  if (gpu) {
    long long b = 1024;
    while (b * 2 <= Q && b * 2 * per_q_ms < 250.0) b *= 2;
    batch = int(std::min<long long>(b, Q));
  }
  if (Q_prev < 0 && !a.validate_only) {
    const long long Q0 = Q;
    while (Q > 1024 && Q * per_q_ms > a.budget_s * 1000.0) Q /= 2;
    if (Q != Q0) std::printf("Q reduzido de %lld para %lld (orcamento %.0f s/rep)\n", Q0, Q, a.budget_s);
  }
  std::printf("Q=%lld, %.3g ms/consulta na calibracao%s\n", Q, per_q_ms,
              gpu ? (", lote " + std::to_string(batch)).c_str() : "");

  // Warmups; o 1o valida contra o oraculo. Nada e medido antes de validar.
  for (int w = 0; w < a.warmup; ++w) {
    run(int(Q), d2.data(), idx.data(), t);
    if (w == 0) {
      const int vq = int(std::min<long long>(Q, a.validate_q));
      std::vector<double> od2;
      std::vector<int> oidx;
      if (!oracle(a, m, ref, qry, vq, od2, oidx)) { std::fprintf(stderr, "oraculo falhou\n"); return 5; }
      if (!validate(od2, oidx, d2.data(), idx.data(), vq, double(R2), ref.n)) {
        gpu_destroy(g);
        return 3;
      }
      if (a.validate_only) {
        gpu_destroy(g);
        return 0;
      }
    }
  }

  fs::path csvp(a.csv);
  if (csvp.has_parent_path()) fs::create_directories(csvp.parent_path());
  const bool fresh = !fs::exists(csvp) || fs::file_size(csvp) == 0;
  FILE* f = std::fopen(a.csv.c_str(), "ab");
  if (!f) { std::fprintf(stderr, "nao abriu %s\n", a.csv.c_str()); return 2; }
  if (fresh) std::fprintf(f, "%s\n", CSV_HEADER);
  const std::string commit = git_commit();
  const char* host = std::getenv("COMPUTERNAME");

  for (int rep = 0; rep < reps; ++rep) {
    if (done.count(rep)) continue;
    t = GpuTimes{};
    const double wall = run(int(Q), d2.data(), idx.data(), t);
    long long hits = 0;
    for (long long j = 0; j < Q; ++j) hits += idx[size_t(j)] >= 0;
    const double total = gpu ? double(t.h2d_ms) + t.kernel_ms + t.d2h_ms : wall;
    const double nsq = (gpu ? double(t.kernel_ms) : wall) * 1e6 / double(Q);
    std::fprintf(f, "%s,%s,%s,%s,%lld,%s,%s,%d,%d,%s,%s,%s,%s,%s,%s,%s,%s,%lld,%d,%d,%s,%s,%s\n",
                 a.structure.c_str(), a.rung.c_str(), a.dataset.c_str(), Ns.c_str(), Q, Rs.c_str(),
                 ORDER, a.session, rep, fmt("%g", a.R_factor).c_str(), fmt("%.6g", nsq).c_str(),
                 fmt("%.6g", total).c_str(), gpu ? fmt("%.6g", t.kernel_ms).c_str() : "",
                 gpu ? fmt("%.6g", t.h2d_ms).c_str() : "", gpu ? fmt("%.6g", t.d2h_ms).c_str() : "",
                 fmt("%.6g", build_ms).c_str(), gpu ? fmt("%.6g", upload_ms).c_str() : "", hits, threads,
                 batch, commit.c_str(), host ? host : "", now_iso().c_str());
    std::fflush(f);
    _commit(_fileno(f));
    std::printf("rep %2d: %10.3f ns/consulta  (total %.1f ms, hits %lld/%lld)\n", rep, nsq, total, hits, Q);
    if (wall > 1.5 * a.budget_s * 1000.0) std::printf("aviso: rep acima do orcamento\n");
  }
  std::fclose(f);
  gpu_destroy(g);
  return 0;
}
