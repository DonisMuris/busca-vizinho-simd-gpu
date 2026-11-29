#include "dataio.h"
#include <cstdio>
#include <fstream>
#include <sstream>

bool load_cloud(const std::string& path, long long max_points, int pad_multiple, Cloud& c,
                std::string& err) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) { err = "nao abriu " + path; return false; }
  const long long bytes = f.tellg();
  if (bytes % 12 != 0) { err = path + ": tamanho nao multiplo de 12"; return false; }
  const long long N = bytes / 12;
  const long long n = (max_points >= 0 && max_points < N) ? max_points : N;
  if (n > (1LL << 30)) { err = path + ": grande demais"; return false; }
  const long long np = (n + pad_multiple - 1) / pad_multiple * pad_multiple;
  std::vector<float>* comp[3] = {&c.x, &c.y, &c.z};
  for (int a = 0; a < 3; ++a) {
    comp[a]->assign(size_t(np), PAD_SENTINEL);
    f.seekg(a * N * 4);
    f.read(reinterpret_cast<char*>(comp[a]->data()), n * 4);
    if (!f) { err = path + ": leitura falhou"; return false; }
  }
  c.n = int(n);
  return true;
}

static std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, sep)) out.push_back(tok);
  return out;
}

bool find_meta(const std::string& path, const std::string& dataset, int K, MetaRow& m,
               std::string& err) {
  std::ifstream f(path);
  if (!f) { err = "nao abriu " + path + " (rode tools/convert.py)"; return false; }
  std::string line;
  std::getline(f, line);  // cabecalho: dataset,K,N,Q,ref,qry,s,R
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const auto p = split(line, ',');
    if (p.size() < 8 || p[0] != dataset) continue;
    if (dataset != "bunny" && std::stoi(p[1]) != K) continue;
    m.dataset = p[0];
    m.K = std::stoi(p[1]);
    m.N = std::stoll(p[2]);
    m.Q = std::stoll(p[3]);
    m.ref = p[4];
    m.qry = p[5];
    m.s = std::stod(p[6]);
    m.R = std::stod(p[7]);
    return true;
  }
  err = "dataset/K nao encontrado em " + path;
  return false;
}

static std::string run_cmd(const char* cmd) {
  std::string out;
  FILE* p = _popen(cmd, "r");
  if (!p) return out;
  char buf[256];
  while (std::fgets(buf, sizeof buf, p)) out += buf;
  _pclose(p);
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
  return out;
}

std::string git_commit() {
  std::string h = run_cmd("git rev-parse --short HEAD 2>NUL");
  if (h.empty()) return "unknown";
  if (!run_cmd("git status --porcelain --untracked-files=no 2>NUL").empty()) h += "-dirty";
  return h;
}
