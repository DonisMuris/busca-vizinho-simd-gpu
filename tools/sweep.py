"""Varredura retomavel do bench (matriz principal, ablacao de R, poda da grade e contadores da GPU).

Uso (na raiz do repo):
  conda run -n busca-vizinho python -I tools/sweep.py --plan n1 --session 1 --dry-run   # o que falta
  conda run -n busca-vizinho python -I tools/sweep.py --plan n1 --session 1 --launch    # desacoplado
  conda run -n busca-vizinho python -I tools/sweep.py --plan n1 --session 1             # neste terminal

--launch grava runs/<id>.cmd e o inicia numa janela propria (sobrevive ao fechamento do terminal
que o lancou); a saida vai para runs/<id>.log. Retomada: rodar o mesmo comando; o bench pula as reps ja
presentes no CSV (chave = struct, rung, dataset, N, Q, R, order, session, rep) e descarta a ultima
linha se estiver incompleta. runs/RUNNING.lock guarda PID, comando e inicio; e removido ao terminar.

Planos:
  main      bf, grid, kdi, kdp x 4 rungs x Lucy K = 14..23, R = 3 s
  ablation  grid, kdi, kdp x 4 rungs x Lucy K = 20, R = {1; 1,5; 2; 5} s (R = 3 s vem do main)
  n1        main + ablation
  poda      grid e grid27 (sem poda), alternadas, x 4 rungs x Lucy K = 20 e 23, R = 3 s
  ncu       ncu --set full no kernel de cada estrutura, Lucy K = 20, R = 3 s: 1 launch completo
            (pula os 2 da calibracao) -> results/prof/ncu_<struct>_lucyK20_R3_s<sessao>.ncu-rep
            + _raw.csv e _details.csv. Nunca cronometrar sob ncu (clock travado, cache limpo): o
            CSV do bench sob ncu e descartavel (runs/ncu_bench.csv).
Filtros (--structs, --rungs, --K) restringem o plano; argumentos apos `--` vao direto ao bench.
O .cmd do --launch usa o mesmo ambiente conda em que o sweep foi chamado.
"""
import argparse
import csv
import ctypes
import datetime as dt
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH = ROOT / "build" / "Release" / "bench.exe"
LOCK = ROOT / "runs" / "RUNNING.lock"


def _find_conda_bat():
    """conda.bat dos .cmd desacoplados: $CONDA_BAT; senao, derivado de $CONDA_EXE (definido pelo conda run);
    senao, o que estiver no PATH."""
    if os.environ.get("CONDA_BAT"):
        return pathlib.Path(os.environ["CONDA_BAT"])
    exe = os.environ.get("CONDA_EXE")
    if exe:
        cand = pathlib.Path(exe).parents[1] / "condabin" / "conda.bat"
        if cand.exists():
            return cand
    found = shutil.which("conda.bat") or shutil.which("conda")
    return pathlib.Path(found) if found else pathlib.Path("conda.bat")


CONDA_BAT = _find_conda_bat()


def _find_ncu():
    """ncu.bat: $NCU; senao, a versao mais recente em Program Files; senao, o que estiver no PATH."""
    if os.environ.get("NCU"):
        return pathlib.Path(os.environ["NCU"])
    base = pathlib.Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation"
    found = sorted(base.glob("Nsight Compute */ncu.bat"))
    return found[-1] if found else pathlib.Path(shutil.which("ncu.bat") or shutil.which("ncu") or "ncu.bat")


NCU = _find_ncu()
PROF = ROOT / "results" / "prof"

STRUCTS = ["bf", "grid", "kdi", "kdp"]
RUNGS = ["scalar", "avx2", "omp", "cuda"]
K_MAIN = list(range(14, 24))
K_ABL = 20
R_MAIN = 3.0
R_ABL = [1.0, 1.5, 2.0, 5.0]
K_PODA = [20, 23]
ORDER = "shuffled"  # ordem das consultas (coluna `order` do CSV)
CONDA_ENV = os.environ.get("CONDA_DEFAULT_ENV") or "busca-vizinho"


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def plan(name):
    cfgs = []
    if name in ("main", "n1"):
        cfgs += [(s, r, k, R_MAIN) for s in STRUCTS for r in RUNGS for k in K_MAIN]
    if name in ("ablation", "n1"):
        cfgs += [(s, r, K_ABL, f) for s in ("grid", "kdi", "kdp") for r in RUNGS for f in R_ABL]
    if name == "poda":
        # GRID e grid27 alternados: uma perturbacao do sistema atinge as duas da mesma forma
        cfgs += [(s, r, k, R_MAIN) for r in RUNGS for k in K_PODA for s in ("grid", "grid27")]
    if name == "ncu":
        cfgs += [(s, "cuda", K_ABL, R_MAIN) for s in STRUCTS]
    return cfgs


def ncu_base(s, k, f, session):
    return PROF / f"ncu_{s}_lucyK{k}_R{fmt_g(f).replace('.', 'p')}_s{session}"


def ncu_done(s, k, f, session):
    b = str(ncu_base(s, k, f, session))
    return all(pathlib.Path(b + ext).exists() for ext in (".ncu-rep", "_raw.csv", "_details.csv"))


def ncu_one(s, k, f, session, passthrough):
    """ncu --set full em 1 launch completo do kernel de `s`; saidas .tmp renomeadas no fim."""
    PROF.mkdir(parents=True, exist_ok=True)
    base = str(ncu_base(s, k, f, session))
    rep = pathlib.Path(base + ".ncu-rep")
    if not rep.exists():
        throwaway = ROOT / "runs" / "ncu_bench.csv"
        throwaway.unlink(missing_ok=True)  # senao o bench acha a rep pronta e nao lanca nada
        kernel = ("grid" if s.startswith("grid") else s) + "_kernel"
        cmd = [str(NCU), "--set", "full", "--import-source", "yes", "-k", f"regex:^{kernel}$",
               "--launch-skip", "2", "--launch-count", "1", "-f", "-o", base + ".tmp",
               str(BENCH), "--struct", s, "--rung", "cuda", "--dataset", "lucy", "--K", str(k),
               "--R-factor", fmt_g(f), "--session", str(session), "--reps", "1",
               "--warmup", "1", "--csv", str(throwaway)] + passthrough
        rc = subprocess.run(cmd, cwd=ROOT).returncode
        tmp = pathlib.Path(base + ".tmp.ncu-rep")
        if rc != 0 or not tmp.exists():
            log(f"ncu falhou (exit {rc}; relatorio {'existe' if tmp.exists() else 'ausente'})")
            return rc or 1
        os.replace(tmp, rep)
    for page, suffix in (("raw", "_raw.csv"), ("details", "_details.csv")):
        out = pathlib.Path(base + suffix)
        if out.exists():
            continue
        tmp = pathlib.Path(base + suffix + ".tmp")
        with open(tmp, "wb") as fh:
            rc = subprocess.run([str(NCU), "--import", str(rep), "--page", page, "--csv"],
                                cwd=ROOT, stdout=fh).returncode
        if rc != 0:
            log(f"export {page} falhou (exit {rc})")
            return rc
        os.replace(tmp, out)
    return 0


def parse_k(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return set(out)


def fmt_g(x):
    return f"{x:g}"  # igual ao fmt("%g") do bench (coluna R_factor)


def lucy_N():
    with open(ROOT / "data" / "bin" / "meta.csv", newline="") as f:
        return {int(r["K"]): r["N"] for r in csv.DictReader(f) if r["dataset"] == "lucy"}


def reps_done(csv_path, session):
    """{(struct, rung, N, R_factor): reps} das linhas completas do CSV."""
    done = {}
    if not csv_path.exists():
        return done
    with open(csv_path, newline="") as f:
        lines = f.read().split("\n")
    rows = csv.DictReader(lines[:-1])  # ultima "linha" = apos o ultimo \n (vazia ou incompleta)
    for r in rows:
        if r.get("dataset") == "lucy" and r.get("session") == str(session) and r.get("order") == ORDER:
            k = (r["struct"], r["rung"], r["N"], r["R_factor"])
            done[k] = done.get(k, 0) + 1
    return done


def pid_alive(pid):
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
    k32.CloseHandle(h)
    return bool(ok) and code.value == 259  # STILL_ACTIVE


def take_lock(cmdline):
    if LOCK.exists():
        info = LOCK.read_text(encoding="utf-8", errors="replace")
        pid = next((int(ln.split("=", 1)[1]) for ln in info.splitlines() if ln.startswith("pid=")), -1)
        if pid > 0 and pid != os.getpid() and pid_alive(pid):
            log(f"ja existe uma varredura viva (pid {pid}); abortando.\n{info}")
            sys.exit(1)
        log(f"lock orfao encontrado (interrupcao anterior); retomando.\n{info}")
    LOCK.parent.mkdir(exist_ok=True)
    tmp = LOCK.with_suffix(".tmp")
    tmp.write_text(f"pid={os.getpid()}\ncmd={cmdline}\nstart={now()}\n", encoding="utf-8")
    os.replace(tmp, LOCK)


def env_snapshot(session):
    out = ROOT / "results" / f"env_s{session}.txt"
    if not out.exists():
        log(f"gerando {out.relative_to(ROOT)}")
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(ROOT / "tools" / "env.ps1"), "-Out", str(out.relative_to(ROOT))], cwd=ROOT)
    if out.exists():
        for ln in out.read_text(encoding="utf-8").splitlines():
            if ln.startswith("PROCTHROTTLEMAX"):
                log(ln + ("" if "AC=99%" in ln else "   <-- AVISO: turbo ligado (coleta pede 99)"))


def launch(args, passthrough):
    run_id = args.id or f"sweep-{args.plan}-s{args.session}-{dt.datetime.now():%Y%m%d-%H%M}"
    cmd_file = ROOT / "runs" / f"{run_id}.cmd"
    log_file = ROOT / "runs" / f"{run_id}.log"
    fwd = [a for a in sys.argv[1:] if a != "--launch"]
    if "--id" not in fwd:
        fwd = ["--id", run_id] + fwd
    py = " ".join(f'"{a}"' if " " in a else a for a in fwd)
    cmd_file.parent.mkdir(exist_ok=True)
    cmd_file.write_text(
        "@echo off\r\n"
        f'cd /d "{ROOT}"\r\n'
        f'echo START %date% %time% >> "{log_file}"\r\n'
        f'call "{CONDA_BAT}" run --no-capture-output -n {CONDA_ENV} python -I -u tools\\sweep.py {py} '
        f'>> "{log_file}" 2>&1\r\n'
        f'echo EXIT=%errorlevel% %date% %time% >> "{log_file}"\r\n',
        encoding="ascii")
    # `start x.cmd` abriria cmd /K (janela fica aberta e segura os pipes de quem lancou): cmd /c.
    flags = 0x01000000 | 0x00000200  # CREATE_BREAKAWAY_FROM_JOB | CREATE_NEW_PROCESS_GROUP
    start = ["cmd", "/c", "start", f"sweep {run_id}", "/min", "cmd", "/c", str(cmd_file)]
    io = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        subprocess.Popen(start, cwd=ROOT, creationflags=flags, close_fds=True, **io)
    except OSError:
        subprocess.Popen(start, cwd=ROOT, creationflags=0x00000200, close_fds=True, **io)
    print(f"lancado: {cmd_file.relative_to(ROOT)}\nlog: {log_file.relative_to(ROOT)}\n"
          f"verificar: type runs\\RUNNING.lock e o fim do log; retomar: rodar o mesmo comando")


def main():
    argv = sys.argv[1:]
    passthrough = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", choices=["main", "ablation", "n1", "poda", "ncu"], default="n1")
    ap.add_argument("--session", type=int, default=1)
    ap.add_argument("--csv", default="results/csv/bench.csv")
    ap.add_argument("--structs", help="ex.: grid,kdi")
    ap.add_argument("--rungs", help="ex.: omp,cuda")
    ap.add_argument("--K", help="ex.: 14-20,23")
    ap.add_argument("--reps", type=int, help="reps por configuracao (padrao do bench: 10 CPU / 30 GPU)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--id", help="nome da execucao (runs/<id>.log)")
    args = ap.parse_args(argv)

    if args.launch:
        launch(args, passthrough)
        return 0

    cfgs = plan(args.plan)
    if args.structs:
        cfgs = [c for c in cfgs if c[0] in args.structs.split(",")]
    if args.rungs:
        cfgs = [c for c in cfgs if c[1] in args.rungs.split(",")]
    if args.K:
        ks = parse_k(args.K)
        cfgs = [c for c in cfgs if c[2] in ks]

    csv_path = ROOT / args.csv
    Ns = lucy_N()
    done = reps_done(csv_path, args.session)
    want = lambda r: args.reps or (30 if r == "cuda" else 10)  # noqa: E731
    is_ncu = args.plan == "ncu"
    if is_ncu:
        todo = [c for c in cfgs if not ncu_done(c[0], c[2], c[3], args.session)]
    else:
        todo = [c for c in cfgs if done.get((c[0], c[1], Ns[c[2]], fmt_g(c[3])), 0) < want(c[1])]
    log(f"plano {args.plan}, sessao {args.session}: {len(cfgs)} configuracoes, {len(todo)} pendentes")
    if args.dry_run:
        for s, r, k, f in cfgs:
            if is_ncu:
                st = "pronto" if ncu_done(s, k, f, args.session) else "pendente"
                print(f"  {s:5s} {r:6s} K={k:2d} R={f:g}s  {ncu_base(s, k, f, args.session).name}: {st}")
            else:
                n = done.get((s, r, Ns[k], fmt_g(f)), 0)
                print(f"  {s:5s} {r:6s} K={k:2d} R={f:g}s  reps no CSV: {n}/{want(r)}")
        return 0
    if is_ncu and not NCU.exists():
        log(f"nao encontrado: {NCU}")
        return 2
    if not BENCH.exists():
        log(f"nao encontrado: {BENCH}")
        return 2

    take_lock(" ".join(sys.argv))
    if not is_ncu:
        env_snapshot(args.session)
    failed = []
    t_start = time.time()
    for i, (s, r, k, f) in enumerate(todo, 1):
        log(f"({i}/{len(todo)}) {'ncu ' if is_ncu else ''}{s} {r} K={k} R={f:g}s")
        t0 = time.time()
        if is_ncu:
            rc = ncu_one(s, k, f, args.session, passthrough)
        else:
            cmd = [str(BENCH), "--struct", s, "--rung", r, "--dataset", "lucy", "--K", str(k),
                   "--R-factor", fmt_g(f), "--session", str(args.session),
                   "--csv", args.csv]
            if args.reps:
                cmd += ["--reps", str(args.reps)]
            cmd += passthrough
            rc = subprocess.run(cmd, cwd=ROOT).returncode
        sys.stdout.flush()
        log(f"({i}/{len(todo)}) exit {rc} em {time.time() - t0:.0f} s")
        if rc != 0:
            failed.append((s, r, k, f, rc))
    log(f"fim: {len(todo)} configuracoes em {(time.time() - t_start) / 60:.1f} min, {len(failed)} falhas")
    for s, r, k, f, rc in failed:
        log(f"  FALHA {s} {r} K={k} R={f:g}s exit {rc}")
    LOCK.unlink(missing_ok=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
