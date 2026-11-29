"""Tabelas 1 e 4 e os valores citados no texto do artigo, calculados a partir de uma coleta.

Uso: conda run -n busca-vizinho python -I tools/numeros.py      (depois de tools/plots.py)
         [--session 1 --repro 2 --omp-session 1 --omp-repro 2 --poda-session 1]

Le results/fig/summary.csv e results/fig/tab3_ncu.csv (gerados pelo plots.py), results/fig/sessions.csv e
results/csv/poda.csv. Sem a 2a sessao, o ncu ou a poda, os valores correspondentes sao omitidos. Duas
grandezas vem dos dados de entrada (data/bin e data/cache); sem eles, da copia em results/fig:
  grade_celulas.csv   celulas nao vazias, capacidade da tabela e pontos por celula da GRID
                      (mesma aritmetica float32 de src/grid.cpp)
  vizinho_real.csv    distancia real do vizinho, em multiplos de s, nas consultas validadas (oraculo)
Saidas em results/fig: tab1_complexidade.{csv,tex}, tab4_ablacao.{csv,tex} e numeros.txt.
"""
import argparse
import math
import os
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "fig"
BIN = ROOT / "data" / "bin"
CACHE = ROOT / "data" / "cache"

RUNGS = ["scalar", "avx2", "omp", "cuda"]
K_ALL = list(range(14, 24))
N20, N23 = 2 ** 20, 2 ** 23
R_ABL = [1.0, 1.5, 2.0, 3.0, 5.0]
LABEL = {"bf": "BF", "grid": "GRID", "kdi": "KD-I", "kdp": "KD-P"}

out_lines = []


def br(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def say(secao, texto, valor):
    out_lines.append(f"{secao:<14} {texto:<62} {valor}")


def write_text(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def medians(s, sess):
    """{(struct, rung, N, R_factor): mediana} da Lucy nas sessoes `sess` ({rung: sessao})."""
    d = s[(s.dataset == "lucy") & (s.order == "shuffled")]
    d = d[d.session == d.rung.map(sess)]
    return d.set_index(["struct", "rung", "N", "R_factor"])["median"], \
        d.set_index(["struct", "rung", "N", "R_factor"])["build_ms"]


def slope(x, y):
    """Expoente b de y = a x^b por minimos quadrados em log-log."""
    return float(np.polyfit(np.log(np.asarray(x, float)), np.log(np.asarray(y, float)), 1)[0])


# --- grandezas que dependem dos dados de entrada -------------------------------------------------

def meta():
    m = pd.read_csv(BIN / "meta.csv")
    return m[m.dataset == "lucy"].set_index("K")


def grade_celulas():
    """Celulas nao vazias da GRID como em src/grid.cpp (float32, h = R (1 + 2^-10), floor)."""
    path = FIG / "grade_celulas.csv"
    if not (BIN / "meta.csv").exists():
        return pd.read_csv(path)
    mt, rows = meta(), []
    configs = [(k, 3.0) for k in K_ALL] + [(20, f) for f in R_ABL if f != 3.0]
    for k, f in configs:
        N = int(mt.loc[k, "N"])
        raw = np.fromfile(BIN / mt.loc[k, "ref"], dtype=np.float32)
        p = raw.reshape(3, -1)[:, :N]
        R = np.float32(f * float(mt.loc[k, "s"]))
        h = np.float32(R * np.float32(1.0 + 1.0 / 1024.0))
        inv_h = np.float32(np.float32(1.0) / h)
        lo = p.min(axis=1)
        c = np.floor((p - lo[:, None]) * inv_h).astype(np.int64)
        keys = (c[0] << 42) | (c[1] << 21) | c[2]
        ncells = int(np.unique(keys).size)
        log2cap = 1
        while (1 << log2cap) < 2 * ncells:
            log2cap += 1
        rows.append({"K": k, "R_factor": f, "N": N, "celulas": ncells, "capacidade": 1 << log2cap,
                     "alfa": ncells / (1 << log2cap), "pts_por_celula": N / ncells})
    t = pd.DataFrame(rows)
    t.to_csv(path, index=False, lineterminator="\n")
    return t


def vizinho_real():
    """Distancia ao vizinho mais proximo (oraculo em double, sem raio), em multiplos de s(N)."""
    path = FIG / "vizinho_real.csv"
    files = [CACHE / f"oracle_lucy_K{k}_v4096.bin" for k in K_ALL]
    if not (BIN / "meta.csv").exists() or not all(f.exists() for f in files):
        return pd.read_csv(path) if path.exists() else None
    mt, rows = meta(), []
    for k, f in zip(K_ALL, files):
        d2 = np.fromfile(f, dtype=np.float64, count=4096)
        d = np.sqrt(d2) / float(mt.loc[k, "s"])
        rows.append({"K": k, "mediana": float(np.median(d)), "p99": float(np.percentile(d, 99)),
                     "dist": d})
    pooled = np.concatenate([r.pop("dist") for r in rows])
    rows.append({"K": "todos", "mediana": float(np.median(pooled)), "p99": float(np.percentile(pooled, 99))})
    t = pd.DataFrame(rows)
    t.to_csv(path, index=False, lineterminator="\n")
    return t


# --- Tabela 1: complexidade -----------------------------------------------------------------------

def tab_complexidade(m, b, cel):
    small = [2 ** k for k in range(14, 19)]
    big = [2 ** k for k in range(19, 24)]
    allN = [2 ** k for k in K_ALL]
    c20 = cel[(cel.K == 20) & (cel.R_factor == 3.0)].iloc[0]
    L20 = N20 // 8
    bytes_pt = {"bf": 12.0, "grid": 12.0 + 16.0 * c20.capacidade / N20,
                "kdi": 12.0 + 8.0 * (L20 - 1) / N20, "kdp": 12.0 + 24.0 * (2 * L20 - 1) / N20}
    cons = {"bf": ("--", r"$\Theta(N)$"), "grid": (r"$O(N \log N)$", r"$O(1)$ esperado"),
            "kdi": (r"$O(N \log N)$", r"$O(\log N)$ esperado"), "kdp": (r"$O(N \log N)$", r"$O(\log N)$ esperado")}
    rows, lines = [], [r"\begin{tabular}{lllrcc}", r"\hline",
                       r"Estrutura & Construção & Consulta & B/ponto & $b$, $N \leq 2^{18}$ & $b$, $N \geq 2^{19}$ \\",
                       r"\hline"]
    for st in ["bf", "grid", "kdi", "kdp"]:
        bs = {(r, rng): slope(Ns, [m[st, r, n, 3.0] for n in Ns])
              for r in ("scalar", "cuda") for rng, Ns in (("pequeno", small), ("grande", big))}
        bb = None if st == "bf" else slope(allN, [b[st, "scalar", n, 3.0] for n in allN])
        rows.append({"struct": st, "bytes_por_ponto": bytes_pt[st], "b_build": bb,
                     **{f"b_{r}_{rng}": v for (r, rng), v in bs.items()}})
        build = cons[st][0] + ("" if bb is None else f" ({br(bb)})")
        lines.append(f"{LABEL[st]} & {build} & {cons[st][1]} & {bytes_pt[st]:.0f} & "
                     f"{br(bs['scalar', 'pequeno'])} / {br(bs['cuda', 'pequeno'])} & "
                     f"{br(bs['scalar', 'grande'])} / {br(bs['cuda', 'grande'])} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    t = pd.DataFrame(rows)
    t.to_csv(FIG / "tab1_complexidade.csv", index=False, lineterminator="\n")
    write_text(FIG / "tab1_complexidade.tex", "\n".join(lines) + "\n")
    lgN8 = slope(small, [math.log2(n / 8) for n in small])
    nlogn = slope(allN, [n * math.log2(n) for n in allN])
    say("Tab. 1", "B/ponto (BF, GRID, KD-I, KD-P), N = 2^20",
        ", ".join(br(bytes_pt[s], 1) for s in ["bf", "grid", "kdi", "kdp"]))
    for _, r in t.iterrows():
        say("Tab. 1", f"b {LABEL[r.struct]}: <=2^18 esc/CUDA | >=2^19 esc/CUDA | construcao",
            f"{br(r.b_scalar_pequeno)} / {br(r.b_cuda_pequeno)} | {br(r.b_scalar_grande)} / "
            f"{br(r.b_cuda_grande)} | {'--' if pd.isna(r.b_build) else br(r.b_build)}")
    cpu_big = [slope(big, [m[st, r, n, 3.0] for n in big]) for st in ("grid", "kdi") for r in ("scalar", "avx2", "omp")]
    say("Sec. 4", "b >= 2^19 da GRID e da KD-I nos 3 degraus de CPU (min-max)",
        f"{br(min(cpu_big))}-{br(max(cpu_big))}")
    say("Sec. 4", "b previsto pela altura lg(N/8), 2^14..2^18", br(lgN8))
    say("Sec. 4", "b previsto por N lg N, 2^14..2^23", br(nlogn))
    say("Sec. 4", "altura da KD-I em 2^14 e 2^23 (niveis)", f"{int(math.log2(2**14 / 8))} e {int(math.log2(2**23 / 8))}")
    say("Sec. 4", "tempo escalar da KD-I, 2^23 / 2^14", br(m["kdi", "scalar", N23, 3.0] / m["kdi", "scalar", 2 ** 14, 3.0], 1))


# --- Tabela 4: ablacao de R -----------------------------------------------------------------------

def tab_ablacao(m, cel):
    rows = []
    for f in R_ABL:
        pc = cel[(cel.K == 20) & (cel.R_factor == f)].iloc[0].pts_por_celula
        rows.append({"R_factor": f, "pts_por_celula": pc,
                     **{r: m["kdi", r, N20, f] / m["grid", r, N20, f] for r in RUNGS}})
    t = pd.DataFrame(rows)
    best = {r: min(R_ABL, key=lambda f: m["grid", r, N20, f]) for r in RUNGS}
    t.to_csv(FIG / "tab4_ablacao.csv", index=False, lineterminator="\n")
    lines = [r"\begin{tabular}{lrrrrr}", r"\hline", r"$R$ & pts/cél. & Esc. & AVX2 & OMP & CUDA \\", r"\hline"]
    for _, r in t.iterrows():
        rs = f"{r.R_factor:g}".replace(".", "{,}")
        lines.append(f"${rs}s$ & {br(r.pts_por_celula, 1)} & " + " & ".join(br(r[x]) for x in RUNGS) + r" \\")
    lines += [r"\hline",
              r"\multicolumn{2}{l}{melhor célula} & "
              + " & ".join(br(m["kdi", r, N20, best[r]] / m["grid", r, N20, best[r]]) for r in RUNGS) + r" \\",
              r"\hline", r"\end{tabular}"]
    write_text(FIG / "tab4_ablacao.tex", "\n".join(lines) + "\n")
    say("Tab. 4", "melhor celula por degrau (R/s) e razao KD-I/GRID",
        ", ".join(f"{r} {best[r]:g}s {br(m['kdi', r, N20, best[r]] / m['grid', r, N20, best[r]])}" for r in RUNGS))
    vence = all(t[r].max() < 1 for r in ("omp", "cuda"))
    say("Sec. 4", "KD-I vence em todos os R com OpenMP e na GPU", "sim" if vence else "NAO")
    kd = [m["kdi", "scalar", N20, f] for f in R_ABL]
    say("Sec. 4", "KD-I escalar em 2^20, min-max sobre R (ns)", f"{min(kd):.0f}-{max(kd):.0f}")
    say("Sec. 4", "GRID escalar em 2^20, R = 1s e R = 5s (ns)",
        f"{m['grid', 'scalar', N20, 1.0]:.0f} e {m['grid', 'scalar', N20, 5.0]:.0f}")
    gc = {f: m["grid", "cuda", N20, f] for f in R_ABL}
    fmin = min(gc, key=gc.get)
    say("Sec. 4", "GRID CUDA em 2^20: minimo (R/s, ns) e valor em R = 5s",
        f"{fmin:g}s {br(gc[fmin], 1)} ns; {br(gc[5.0], 1)} ns")


# --- numeros do texto -----------------------------------------------------------------------------

def contadores(ncu):
    """Contadores da GPU (Nsight Compute)."""
    t = ncu.set_index("metrica")
    ins, cyc = t.loc["instruções de warp / 32 consultas"], t.loc["ciclos de warp por instrução emitida"]
    occ, thr, l2 = t.loc["ocupação alcançada (\\%)"], t.loc["threads ativas por warp (de 32)"], t.loc["acerto L2 (\\%)"]
    say("Sec. 4", "GRID executa x mais instrucoes que a KD-I", br(ins.grid / ins.kdi, 1))
    say("Sec. 4", "acerto no L2, GRID e KD-I (%)", f"{br(l2.grid, 0)} e {br(l2.kdi, 0)}")
    say("Sec. 4", "ocupacao (GRID, KD-I, KD-P) e threads ativas (min-max)",
        f"{br(occ.grid, 1)}, {br(occ.kdi, 1)}, {br(occ.kdp, 1)}; {br(min(thr.grid, thr.kdi, thr.kdp), 1)}-"
        f"{br(max(thr.grid, thr.kdi, thr.kdp), 1)}")
    say("Sec. 4", "KD-I/GRID na GPU: instrucoes x ciclos/instrucao = produto",
        f"{br(ins.kdi / ins.grid)} x {br(cyc.kdi / cyc.grid)} = {br(ins.kdi / ins.grid * cyc.kdi / cyc.grid)}")
    say("Sec. 4", "KD-P/KD-I na GPU: instrucoes x ciclos/instrucao = produto",
        f"{br(ins.kdp / ins.kdi)} x {br(cyc.kdp / cyc.kdi)} = {br(ins.kdp / ins.kdi * cyc.kdp / cyc.kdi)}")
    say("Sec. 4", "instrucoes por warp KD-P e KD-I; ciclos KD-P e KD-I",
        f"{ins.kdp:.0f} e {ins.kdi:.0f}; {cyc.kdp:.0f} e {cyc.kdi:.0f}")


def distancias(viz):
    """Distancia real do vizinho."""
    v = viz[viz.K.astype(str) == "todos"].iloc[0]
    vk = viz[viz.K.astype(str) != "todos"]
    say("Sec. 4", "vizinho real / s: mediana e p99 (todas as N)", f"{br(v.mediana, 2)} e {br(v.p99, 2)}")
    say("Sec. 4", "vizinho real / s por N: mediana min-max, p99 min-max",
        f"{br(vk.mediana.min())}-{br(vk.mediana.max())}, {br(vk.p99.min())}-{br(vk.p99.max())}")


def texto(s, m, b, m2, cel, viz, ncu):
    Ns = [2 ** k for k in K_ALL]
    ratio = {(r, n): m["kdi", r, n, 3.0] / m["grid", r, n, 3.0] for r in RUNGS for n in Ns}
    ratio2 = {} if m2.empty else {(r, n): m2["kdi", r, n, 3.0] / m2["grid", r, n, 3.0] for r in RUNGS for n in Ns}
    wins = sum(v < 1 for v in ratio.values())
    wins2 = sum(v < 1 for v in ratio2.values())
    say("Resumo", "KD-I vence a GRID (sessao principal) / (2a sessao)",
        f"{wins} de 40 / " + (f"{wins2} de 40" if ratio2 else "--"))
    exc = [f"{r} 2^{int(math.log2(n))} {br(v)}" for (r, n), v in ratio.items() if v >= 1]
    exc2 = [f"{r} 2^{int(math.log2(n))} {br(v)}" for (r, n), v in ratio2.items() if v >= 1]
    say("Sec. 4", "excecoes (KD-I/GRID >= 1), sessao principal", "; ".join(exc))
    if ratio2:
        say("Sec. 4", "excecoes, 2a sessao", "; ".join(exc2))
    gm = {r: math.exp(np.mean([math.log(ratio[r, n]) for n in Ns])) for r in RUNGS}
    say("Sec. 4", "media geometrica de KD-I/GRID sobre N (esc, AVX2, OMP, CUDA)", ", ".join(br(gm[r]) for r in RUNGS))
    say("Sec. 4", "KD-I/GRID em 2^20 (esc, AVX2, OMP, CUDA)", ", ".join(br(ratio[r, N20]) for r in RUNGS))
    say("Sec. 4", "KD-I/GRID em 2^23 (esc, AVX2, OMP, CUDA)", ", ".join(br(ratio[r, N23]) for r in RUNGS))
    cai = all(all(rt[RUNGS[i], n] > rt[RUNGS[i + 1], n] for i in range(3)) for rt in (ratio, ratio2) if rt
              for n in Ns if n >= 2 ** 19)
    say("Sec. 4", "para N >= 2^19, KD-I/GRID cai a cada degrau (nas sessoes disponiveis)", "sim" if cai else "NAO")
    bf = [m["bf", r, n, 3.0] / m["kdi", r, n, 3.0] for r in RUNGS for n in Ns]
    say("Sec. 4", "BF / KD-I, min e max", f"{br(min(bf), 1)}x e {br(max(bf) / 1e4, 1)}e4x")
    if ncu is not None:
        contadores(ncu)
    if viz is not None:
        distancias(viz)
    # ganhos de cada degrau
    for st in ("kdi", "grid"):
        g = [m[st, "scalar", n, 3.0] / m[st, "avx2", n, 3.0] for n in Ns]
        o = [m[st, "avx2", n, 3.0] / m[st, "omp", n, 3.0] for n in Ns]
        say("Sec. 4", f"{LABEL[st]}: AVX2 sobre escalar; OpenMP sobre AVX2 (min-max)",
            f"{br(min(g))}-{br(max(g))}; {br(min(o), 1)}-{br(max(o), 1)}")
    # layout
    kp = {(r, n): m["kdp", r, n, 3.0] / m["kdi", r, n, 3.0] for r in RUNGS for n in Ns}
    cpu = ("scalar", "avx2", "omp")
    say("Sec. 4", "KD-P/KD-I na CPU ate 2^19 (min-max)", f"{br(min(kp[r, n] for r in cpu for n in Ns if n <= 2**19))}-"
        f"{br(max(kp[r, n] for r in cpu for n in Ns if n <= 2**19))}")
    say("Sec. 4", "KD-P/KD-I na CPU a partir de 2^20 (min-max)", f"{br(min(kp[r, n] for r in cpu for n in Ns if n >= N20))}-"
        f"{br(max(kp[r, n] for r in cpu for n in Ns if n >= N20))}")
    say("Sec. 4", "KD-P/KD-I na GPU: 2^14; a partir de 2^17 (min-max)",
        f"{br(kp['cuda', 2**14])}; {br(min(kp['cuda', n] for n in Ns if n >= 2**17))}-"
        f"{br(max(kp['cuda', n] for n in Ns if n >= 2**17))}")
    mib = lambda bpp, n: bpp * n / 2 ** 20  # noqa: E731
    say("Sec. 4", "dados quentes da KD-P (18 B/ponto) em 2^19, 2^20 e 2^17 (MiB)",
        f"{br(mib(18, 2**19), 0)}, {br(mib(18, 2**20), 0)}, {br(mib(18, 2**17), 2)}")
    # grade
    c3 = cel[cel.R_factor == 3.0]
    c20 = c3[c3.K == 20].iloc[0]
    a = c20.alfa
    say("Sec. 2", "fator de carga da tabela em 2^20; maximo sobre N", f"{br(a)}; {br(c3.alfa.max())}")
    say("Sec. 2", "sondas previstas por Knuth: busca com e sem sucesso",
        f"{br((1 + 1 / (1 - a)) / 2, 1)} e {br((1 + 1 / (1 - a) ** 2) / 2, 1)}")
    say("Sec. 2", "pontos por celula nao vazia, R = 3s, min-max sobre N",
        f"{br(c3.pts_por_celula.min(), 1)}-{br(c3.pts_por_celula.max(), 1)}")
    # construcao e ponto de equilibrio
    say("Sec. 5", "construcao KD-I / GRID em 2^20 e 2^23",
        f"{br(b['kdi', 'scalar', N20, 3.0] / b['grid', 'scalar', N20, 3.0], 1)} e "
        f"{br(b['kdi', 'scalar', N23, 3.0] / b['grid', 'scalar', N23, 3.0], 1)}")
    eq = {r: (b["kdi", r, N20, 3.0] - b["grid", r, N20, 3.0]) * 1e6 / (m["grid", r, N20, 3.0] - m["kdi", r, N20, 3.0])
          for r in ("scalar", "omp", "cuda")}
    say("Sec. 5", "consultas para pagar a construcao em 2^20 (esc, OMP, CUDA; milhoes)",
        ", ".join(br(eq[r] / 1e6, 1) for r in ("scalar", "omp", "cuda")))
    say("Sec. 5", "iteracoes de ICP com 2^20 pontos na GPU", br(eq["cuda"] / N20, 1))
    kp_max = max(kp["cuda", n] for n in Ns)
    say("Resumo", "custo maximo dos ponteiros na GPU (KD-P/KD-I)", br(kp_max))


def metodologia(m2, session, poda_session):
    if not m2.empty:
        sess = pd.read_csv(FIG / "sessions.csv")
        for r in RUNGS:
            e = sess[sess.rung == r]
            say("Sec. 3", f"divergencia mediana entre sessoes, {r} (%)", br(100 * (e.ratio - 1).abs().median(), 1))
    raw = pd.read_csv(ROOT / "results" / "csv" / "bench.csv")
    d = raw[(raw.dataset == "lucy") & (raw.R_factor == 3.0) & (raw.session == session)]
    f = d.hits / d.Q
    say("Sec. 3", "consultas com vizinho em R = 3s (%, mediana e minimo)", f"{br(100 * f.median(), 2)} e {br(100 * f.min(), 2)}")
    poda = ROOT / "results" / "csv" / "poda.csv"
    if poda.exists():
        p = pd.read_csv(poda)
        p = p[p.session == poda_session].groupby(["struct", "rung", "N"])["ns_per_query"].median()
        if not p.empty:
            r = {(rung, n): p["grid27", rung, n] / p["grid", rung, n] for rung in RUNGS for n in (N20, N23)}
            say("Sec. 3", f"poda: grid27 / GRID (sessao {poda_session}; 4 degraus, 2^20 e 2^23; min-max)",
                f"{br(min(r.values()), 1)}-{br(max(r.values()), 1)}")
            say("Sec. 3", "poda: grid27 / GRID por degrau (2^20 e 2^23)",
                "; ".join(f"{rung} {br(r[rung, N20], 1)} e {br(r[rung, N23], 1)}" for rung in RUNGS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, default=1, help="sessao principal")
    ap.add_argument("--repro", type=int, default=2, help="2a sessao")
    ap.add_argument("--omp-session", type=int, help="sessao da rung OMP, se for outra")
    ap.add_argument("--omp-repro", type=int, help="2a sessao da OMP, se for outra")
    ap.add_argument("--poda-session", type=int, help="sessao do results/csv/poda.csv (padrao: --session)")
    a = ap.parse_args()
    omp, omp2, poda = a.omp_session or a.session, a.omp_repro or a.repro, a.poda_session or a.session
    s = pd.read_csv(FIG / "summary.csv")
    m, b = medians(s, {r: omp if r == "omp" else a.session for r in RUNGS})
    m2, _ = medians(s, {r: omp2 if r == "omp" else a.repro for r in RUNGS})
    cel, viz = grade_celulas(), vizinho_real()
    f_ncu = FIG / "tab3_ncu.csv"
    ncu = pd.read_csv(f_ncu) if f_ncu.exists() else None
    tab_complexidade(m, b, cel)
    tab_ablacao(m, cel)
    texto(s, m, b, m2, cel, viz, ncu)
    metodologia(m2, a.session, poda)
    order = ["Resumo", "Sec. 2", "Sec. 3", "Sec. 4", "Tab. 1", "Tab. 4", "Sec. 5"]
    out_lines.sort(key=lambda ln: order.index(ln[:14].strip()) if ln[:14].strip() in order else 99)
    head = ("# Valores citados no artigo, calculados a partir de results/ (tools/numeros.py).\n"
            f"# Sessoes: escalar, AVX2 e CUDA da sessao {a.session} (2a sessao: {a.repro}); OpenMP da {omp} (2a: {omp2}); "
            f"poda: sessao {poda}.\n")
    write_text(FIG / "numeros.txt", head + "\n".join(out_lines) + "\n")
    print(head + "\n".join(out_lines))


if __name__ == "__main__":
    main()
