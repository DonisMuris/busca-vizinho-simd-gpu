"""Figuras e tabelas a partir dos CSVs do bench e dos relatorios do Nsight Compute.

Uso: conda run -n busca-vizinho python -I tools/plots.py [--csv results/csv/bench.csv ...] [--out results/fig]
         [--session 1 --repro 2 --omp-session 1 --omp-repro 2] [--prof results/prof]

Saidas (em --out), com a numeracao do artigo:
  summary.csv            mediana e IQR de ns/consulta (e mediana do build_ms) por configuracao
  fig2_ns_por_consulta   Figura 2: ns/consulta x N, um painel por rung (Lucy, R = 3s)
  fig3_razoes            Figura 3: (a) KD-I/GRID e (b) KD-P/KD-I x N, uma linha por rung (+ .csv)
  tab2_tempos.{csv,tex}  Tabela 2: ns/consulta (mediana) e construcao em N = 2^20 e 2^23 (IQR no .csv)
  tab3_ncu.{csv,tex}     Tabela 3: metricas do ncu (--set full, N = 2^20); o .csv guarda todas
  sessions.csv           razao das medianas entre as duas sessoes de cada rung
As Tabelas 1 e 4 e os numeros citados no texto saem de tools/numeros.py, que le o summary.csv.
"""
import argparse
import math
import os
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Cor e marcador seguem a estrutura, em ordem fixa. As figuras mostram GRID, KD-I e KD-P (a BF fica fora
# da escala); as cores distinguem-se entre si e do fundo, e o marcador repete a distincao sem depender da cor.
STRUCTS = ["bf", "grid", "kdi", "kdp"]
PLOT_STRUCTS = ["grid", "kdi", "kdp"]
LABEL = {"bf": "BF", "grid": "GRID", "kdi": "KD-I", "kdp": "KD-P"}
COLOR = {"bf": "#898781", "grid": "#eb6834", "kdi": "#1baf7a", "kdp": "#6250d6"}
MARKER = {"bf": "o", "grid": "s", "kdi": "^", "kdp": "D"}
RUNGS = ["scalar", "avx2", "omp", "cuda"]
RUNG_LABEL = {"scalar": "Escalar", "avx2": "AVX2", "omp": "AVX2 + OpenMP", "cuda": "CUDA"}
# Rungs sao ordenadas: rampa de um so matiz, do mais claro (escalar) ao mais escuro (CUDA).
RUNG_COLOR = {"scalar": "#86b6ef", "avx2": "#3987e5", "omp": "#1c5cab", "cuda": "#0d366b"}
RUNG_MARKER = {"scalar": "o", "avx2": "s", "omp": "^", "cuda": "D"}
KEYS = ["struct", "rung", "dataset", "N", "R_factor", "order", "session"]
R_MAIN = 3.0
N_MAIN = 2 ** 20

# Figuras geradas na largura exata do texto do artigo (SBC: 21 cm - 2 x 3 cm = 15 cm), sem reescala no
# LaTeX: as fontes saem no tamanho nominal. Sans (Arial, metrica da Helvetica) como as legendas da SBC.
TEXT_W = 15 / 2.54
INK, INK2, MUTED, GRID_C, WASH = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#f3f2ee"
plt.rcParams.update({
    "font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 8, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "axes.titlepad": 4, "axes.labelsize": 8, "legend.fontsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 0, "grid.color": GRID_C, "grid.linewidth": 0.5,
    "lines.linewidth": 1.4, "lines.markersize": 3.8, "lines.markeredgewidth": 0.7,
    "lines.markeredgecolor": "white", "lines.solid_joinstyle": "round", "lines.solid_capstyle": "round",
    "legend.frameon": False, "legend.handlelength": 1.8, "legend.columnspacing": 1.6,
    "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.03,
    "pdf.fonttype": 42, "savefig.dpi": 200,
})

COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))  # decimal com virgula (artigo em PT-BR)


def br(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def summarize(df):
    g = df.groupby(KEYS, as_index=False)
    s = g["ns_per_query"].agg(median="median", q1=lambda x: x.quantile(0.25),
                              q3=lambda x: x.quantile(0.75), reps="count")
    b = g["build_ms"].median()
    return s.merge(b, on=KEYS).sort_values(KEYS)


def save(fig, out, name):
    """Sem bbox_inches='tight': o PDF mantem a largura exata de TEXT_W (o LaTeX nao reescala).
    O PDF sai sem data de criacao, para que a mesma entrada gere o mesmo arquivo."""
    for ext in ("pdf", "png"):
        tmp = out / f"{name}.tmp.{ext}"
        fig.savefig(tmp, metadata={"CreationDate": None} if ext == "pdf" else None)
        os.replace(tmp, out / f"{name}.{ext}")
    plt.close(fig)


def write_text(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def main_slice(s, session, order="shuffled"):
    """session: int ou {rung: sessao} (a OMP vem de outra sessao: ver --omp-session)."""
    want = s.rung.map(session) if isinstance(session, dict) else session
    return s[(s.dataset == "lucy") & (s.session == want) & (s.order == order)]


def shared_legend(fig, axes, labels_order):
    """Uma legenda so, em uma linha acima dos paineis (sempre presente para >= 2 series)."""
    handles, labels = [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    idx = sorted(range(len(labels)), key=lambda i: labels_order.index(labels[i]))
    return fig.legend([handles[i] for i in idx], [labels[i] for i in idx], loc="outside upper center",
                      ncol=len(labels), borderaxespad=0.2, handletextpad=0.5)


def log2_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks([2 ** k for k in (14, 17, 20, 23)])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"$2^{{{round(math.log2(v))}}}$" if v > 0 else ""))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def log125_yaxis(ax):
    """Eixo log com marcas limpas (1, 2, 3, 5, 7 x 10^k) e virgula decimal; sem marcas menores."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0, 7.0)))
    ax.yaxis.set_major_formatter(COMMA)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=()))
    ax.grid(True, which="major", axis="y")
    ax.set_axisbelow(True)


def fit_log_ylim(ax, values, pad=1.12):
    """Limites com folga multiplicativa fixa, para que cada painel mostre 3 a 5 marcas."""
    v = pd.concat(values)
    ax.set_ylim(v.min() / pad, v.max() * pad)


def series(ax, x, e, color, marker, label):
    """Linha + marcador com anel branco; IQR como barra vertical fina (quase sempre menor que o marcador).
    A barra entra sem rotulo, para a legenda mostrar so linha e marcador."""
    yerr = [e["median"] - e["q1"], e["q3"] - e["median"]]
    ax.errorbar(x, e["median"], yerr=yerr, fmt="none", ecolor=color, elinewidth=0.8, capsize=0)
    ax.plot(x, e["median"], color=color, marker=marker, label=label)
    return e["q1"], e["q3"]


def fig_ns_vs_N(s, out, session):
    d = main_slice(s, session)
    d = d[d.R_factor == R_MAIN]
    if d.empty:
        print("fig2: sem dados da lucy")
        return
    # Sem a BF: ela fica de 10x a 4e4x acima da KD-I e, no mesmo eixo, esmagaria as outras (ver Tabela 2).
    fig, axes = plt.subplots(1, len(RUNGS), figsize=(TEXT_W, 1.7), layout="constrained")
    for ax, rung in zip(axes, RUNGS):
        ax.set_title(RUNG_LABEL[rung])
        log2_axis(ax)
        log125_yaxis(ax)
        ext = []
        for st in PLOT_STRUCTS:
            e = d[(d.rung == rung) & (d.struct == st)].sort_values("N")
            if not e.empty:
                ext += series(ax, e["N"], e, COLOR[st], MARKER[st], LABEL[st])
        fit_log_ylim(ax, ext)
    axes[0].set_ylabel("ns por consulta")
    fig.supxlabel("N (pontos na referência)", fontsize=8, color=INK2)
    shared_legend(fig, axes, [LABEL[x] for x in PLOT_STRUCTS])
    save(fig, out, "fig2_ns_por_consulta")
    print(f"fig2: {len(d)} pontos -> {out / 'fig2_ns_por_consulta.pdf'}")


def ratio_table(d, num, den):
    a = d[d.struct == num].set_index(["rung", "N"])["median"]
    b = d[d.struct == den].set_index(["rung", "N"])["median"]
    return (a / b).dropna().rename("ratio").reset_index()


def fig_ratios(s, out, session):
    d = main_slice(s, session)
    d = d[d.R_factor == R_MAIN]
    # (numerador, denominador, titulo, rotulo da regiao sombreada, regiao abaixo de 1?)
    pairs = [("kdi", "grid", "(a) KD-I / GRID", "KD-I mais rápida", True),
             ("kdp", "kdi", "(b) KD-P / KD-I", "KD-P mais lenta", False)]
    tabs = [ratio_table(d, n, m) for n, m, *_ in pairs]
    if all(t.empty for t in tabs):
        print("fig3: sem dados")
        return
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 1.8), layout="constrained")
    for ax, t, (_, _, title, region, below) in zip(axes, tabs, pairs):
        ax.set_title(title)
        log2_axis(ax)
        ax.grid(True, which="major", axis="y")
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(COMMA)
        for rung in RUNGS:
            e = t[t.rung == rung].sort_values("N")
            if not e.empty:
                ax.plot(e["N"], e["ratio"], color=RUNG_COLOR[rung], marker=RUNG_MARKER[rung],
                        label=RUNG_LABEL[rung], zorder=3)
        # Referencia em 1 (empate) e a regiao do resultado, numa lavagem neutra com rotulo em tinta suave.
        lo, hi = ax.get_ylim()
        lo, hi = min(lo, 0.95), max(hi, 1.05)
        if below:
            lo -= 0.06 * (hi - lo)  # folga para o rotulo da regiao, abaixo das curvas
        ax.set_ylim(lo, hi)
        ax.axhspan(lo if below else 1.0, 1.0 if below else hi, color=WASH, zorder=0, linewidth=0)
        ax.axhline(1.0, color=INK2, linewidth=0.8, zorder=1)
        # (a): canto inferior direito (livre: as curvas ficam acima de 0,6 em 2^23); (b): superior esquerdo.
        ax.text(0.98 if below else 0.02, 0.04 if below else 0.95, region, transform=ax.transAxes, color=INK2,
                fontsize=7.5, va="bottom" if below else "top", ha="right" if below else "left")
    axes[0].set_ylabel("razão das medianas")
    fig.supxlabel("N (pontos na referência)", fontsize=8, color=INK2)
    shared_legend(fig, axes, [RUNG_LABEL[r] for r in RUNGS])
    save(fig, out, "fig3_razoes")
    pd.concat([t.assign(pair=f"{n}/{m}") for t, (n, m, *_) in zip(tabs, pairs)]).to_csv(
        out / "fig3_razoes.csv", index=False, lineterminator="\n")
    print(f"fig3: -> {out / 'fig3_razoes.pdf'}")


def tab_ns(s, out, session, Ns=(2 ** 20, 2 ** 23)):
    d = main_slice(s, session)
    d = d[(d.R_factor == R_MAIN) & d.N.isin(Ns)]
    if d.empty:
        print("tab2: sem dados")
        return
    rows = []
    for N in Ns:
        for st in STRUCTS:
            e = d[(d.N == N) & (d.struct == st)]
            if e.empty:
                continue
            row = {"N": N, "struct": st, "build_ms": e["build_ms"].median()}
            for rung in RUNGS:
                r = e[e.rung == rung]
                if not r.empty:
                    r = r.iloc[0]
                    row[f"{rung}_median"], row[f"{rung}_q1"], row[f"{rung}_q3"] = r["median"], r["q1"], r["q3"]
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(out / "tab2_tempos.csv", index=False, lineterminator="\n")

    def cell(row, rung):
        """Mediana com 3 algarismos significativos e unidade (ns, µs, ms); o IQR fica no CSV e na legenda."""
        m = row.get(f"{rung}_median")
        if pd.isna(m):
            return "--"
        v, unit = (m / 1e6, "ms") if m >= 1e6 else ((m / 1e3, r"$\mu$s") if m >= 1e3 else (m, "ns"))
        nd = 0 if v >= 100 else (1 if v >= 10 else 2)
        return f"{br(v, nd)} {unit}"

    iqr = [(row[f"{r}_q3"] - row[f"{r}_q1"]) / row[f"{r}_median"]
           for _, row in t.iterrows() for r in RUNGS if not pd.isna(row.get(f"{r}_median"))]
    print(f"tab2: IQR relativo mediano {100 * pd.Series(iqr).median():.1f}%, max {100 * max(iqr):.1f}%")

    lines = [r"\begin{tabular}{llrrrrr}", r"\hline",
             "$N$ & Estrutura & " + " & ".join(RUNG_LABEL[r] for r in RUNGS) + r" & Build (ms) \\", r"\hline"]
    for N in Ns:
        sub = t[t.N == N]
        for i, (_, row) in enumerate(sub.iterrows()):
            n_txt = f"$2^{{{int(N).bit_length() - 1}}}$" if i == 0 else ""
            build = "--" if row["struct"] == "bf" else br(row["build_ms"], 0 if row["build_ms"] >= 100 else 1)
            lines.append(f"{n_txt} & {LABEL[row['struct']]} & " + " & ".join(cell(row, r) for r in RUNGS)
                         + f" & {build} \\\\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    write_text(out / "tab2_tempos.tex", "\n".join(lines) + "\n")
    print(f"tab2: {len(t)} linhas -> {out / 'tab2_tempos.tex'}")


# (secao, metrica no details do ncu, rotulo, casas decimais, transformacao com o no. de consultas Q)
NCU_METRICS = [
    ("GPU Speed Of Light Throughput", "Duration", "ns/consulta (sob ncu, clock base)", 2, lambda v, q: v * 1e6 / q),
    ("Instruction Statistics", "Executed Instructions", "instruções de warp / 32 consultas", 0,
     lambda v, q: v / (q / 32)),
    ("Warp State Statistics", "Avg. Active Threads Per Warp", "threads ativas por warp (de 32)", 1, None),
    ("Source Counters", "Branch Efficiency", "eficiência de desvio (\\%)", 1, None),
    ("Memory Workload Analysis", "L1/TEX Hit Rate", "acerto L1/TEX (\\%)", 1, None),
    ("Memory Workload Analysis", "L2 Hit Rate", "acerto L2 (\\%)", 1, None),
    ("GPU Speed Of Light Throughput", "DRAM Throughput", "vazão de DRAM (\\% do pico)", 1, None),
    ("Memory Workload Analysis", "Memory Throughput", "vazão de memória (GB/s)", 0, None),
    ("Occupancy", "Achieved Occupancy", "ocupação alcançada (\\%)", 1, None),
    ("Warp State Statistics", "Warp Cycles Per Issued Instruction", "ciclos de warp por instrução emitida", 1,
     None),
    ("Launch Statistics", "Registers Per Thread", "registradores por thread", 0, None),
]
# Linhas da Tabela 3 do artigo (so as metricas discutidas no texto; o CSV guarda todas), com o rotulo
# usado no artigo. A BF fica fora da tabela.
NCU_TEX_ROWS = {
    "instruções de warp / 32 consultas": "instruções",
    "threads ativas por warp (de 32)": r"\textit{threads} ativas (de 32)",
    "acerto L2 (\\%)": r"acerto no L2 (\%)",
    "ocupação alcançada (\\%)": r"ocupação alcançada (\%)",
    "ciclos de warp por instrução emitida": "ciclos por instrução",
}
NCU_TEX_STRUCTS = ["grid", "kdi", "kdp"]


def parse_br(v):
    """'13.360.930,67' -> 13360930.67 (CSV do ncu no locale PT-BR)."""
    return float(str(v).replace(".", "").replace(",", "."))


# Unidades variaveis do ncu -> ms (tempo) e GB/s (vazao).
UNIT_SCALE = {"ns": 1e-6, "nsecond": 1e-6, "us": 1e-3, "usecond": 1e-3, "ms": 1.0, "msecond": 1.0,
              "s": 1e3, "second": 1e3, "Kbyte/s": 1e-6, "Mbyte/s": 1e-3, "Gbyte/s": 1.0, "Tbyte/s": 1e3}


def ncu_value(r):
    v = parse_br(r["Metric Value"].iloc[0])
    unit = r["Metric Unit"].iloc[0]
    return v * UNIT_SCALE.get(unit, 1.0) if isinstance(unit, str) else v


def tab_ncu(prof, out, session):
    vals, found = {}, []
    for st in STRUCTS:
        p = prof / f"ncu_{st}_lucyK20_R3_s{session}_details.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, dtype=str)
        q = parse_br(d[(d["Section Name"] == "Launch Statistics") & (d["Metric Name"] == "Threads")]
                     ["Metric Value"].iloc[0])
        for sec, met, lab, nd, f in NCU_METRICS:
            r = d[(d["Section Name"] == sec) & (d["Metric Name"] == met)]
            if r.empty:
                continue
            v = ncu_value(r)
            vals[(lab, st)] = f(v, q) if f else v
        found.append(st)
    if not found:
        print(f"tab3: sem relatorios do ncu da sessao {session} em {prof}")
        return
    t = pd.DataFrame([{"metrica": lab, **{st: vals.get((lab, st)) for st in found}}
                      for _, _, lab, _, _ in NCU_METRICS])
    t.to_csv(out / "tab3_ncu.csv", index=False, lineterminator="\n")
    nds = {lab: nd for _, _, lab, nd, _ in NCU_METRICS}
    cols = [st for st in NCU_TEX_STRUCTS if st in found]
    lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\hline",
             r"Por \textit{warp}, $N = 2^{20}$ & " + " & ".join(LABEL[x] for x in cols) + r" \\", r"\hline"]
    for _, row in t.iterrows():
        if row["metrica"] not in NCU_TEX_ROWS:
            continue
        cells = ["--" if pd.isna(row[st]) else br(row[st], nds[row["metrica"]]) for st in cols]
        lines.append(f"{NCU_TEX_ROWS[row['metrica']]} & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    write_text(out / "tab3_ncu.tex", "\n".join(lines) + "\n")
    print(f"tab3: {len(found)} kernels -> {out / 'tab3_ncu.tex'}")


def sessions_check(s, out, pairs):
    """Reprodutibilidade: razao das medianas entre as duas sessoes de cada rung ({rung: (a, b)})."""
    ka = [k for k in KEYS if k != "session"]
    parts = []
    for rung, (a, b) in pairs.items():
        e = s[s.rung == rung]
        x = e[e.session == a].set_index(ka)["median"]
        y = e[e.session == b].set_index(ka)["median"]
        r = (y / x).dropna()
        if r.empty:
            print(f"sessoes {rung}: sem pares {a}/{b}")
            continue
        dev = (r - 1).abs()
        print(f"sessoes {rung} {b}/{a}: {len(r)} configuracoes; |desvio| mediano {100 * dev.median():.1f}%, "
              f"p90 {100 * dev.quantile(0.9):.1f}%, max {100 * dev.max():.1f}%")
        parts.append(r.rename("ratio").reset_index().assign(sessions=f"{b}/{a}"))
    if parts:
        pd.concat(parts).to_csv(out / "sessions.csv", index=False, lineterminator="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", default=[str(ROOT / "results" / "csv" / "bench.csv")])
    ap.add_argument("--out", default=str(ROOT / "results" / "fig"))
    ap.add_argument("--session", type=int, default=1, help="sessao usada nas figuras e tabelas")
    ap.add_argument("--repro", type=int, default=2, help="2a sessao, para a reprodutibilidade")
    ap.add_argument("--omp-session", type=int, help="sessao da rung OMP, se for outra (padrao: --session)")
    ap.add_argument("--omp-repro", type=int, help="2a sessao da OMP, se for outra (padrao: --repro)")
    ap.add_argument("--prof", default=str(ROOT / "results" / "prof"))
    args = ap.parse_args()
    args.omp_session = args.omp_session or args.session
    args.omp_repro = args.omp_repro or args.repro
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(c) for c in args.csv], ignore_index=True)
    s = summarize(df)
    tmp = out / "summary.tmp.csv"
    s.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, out / "summary.csv")
    print(f"summary: {len(s)} configuracoes -> {out / 'summary.csv'}")
    sess = {r: (args.omp_session if r == "omp" else args.session) for r in RUNGS}
    print(f"sessoes usadas: {sess}")
    fig_ns_vs_N(s, out, sess)
    fig_ratios(s, out, sess)
    tab_ns(s, out, sess)
    tab_ncu(pathlib.Path(args.prof), out, args.session)
    sessions_check(s, out, {r: ((args.omp_session, args.omp_repro) if r == "omp" else (args.session, args.repro))
                            for r in RUNGS})


if __name__ == "__main__":
    main()
