"""Conversao unica dos dados brutos para .bin float32 SoA cru: x[N], y[N], z[N] (N = bytes / 12).

Uso: conda run -n busca-vizinho python -I tools/convert.py [--force]

Saidas em data/bin/:
  bunny_ref.bin       bun000 (frame do mundo: pose identidade no bun.conf)
  bunny_qry.bin       bun045 levado ao mundo pela pose do bun.conf (ground truth)
  bun045_raw.bin      bun045 no frame do scan (entrada do ICP)
  bunny_pose.txt      pose ground truth do bun045 (mundo <- scan): R (3x3) e t
  lucy_ref_nK.bin     subamostra de N = 2^K pontos da Lucy (prefixos de uma permutacao: conjuntos aninhados)
  lucy_qry_nK.bin     Q = 2^20 consultas para N = 2^K (subamostra disjunta + rotacao/translacao + ruido,
                      todos proporcionais a s(N))
  meta.csv            dataset, K, N, Q, ref, qry, s, R
Registra tamanho e sha256 em data/MANIFEST.txt; se tudo bater, nao regenera.
"""
import argparse
import hashlib
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "bin"
MANIFEST = ROOT / "data" / "MANIFEST.txt"

SEED = 20261109
LUCY_K = range(14, 24)  # N = 2^14 ... 2^23
Q_LOG2 = 20
R_FACTOR = 3.0  # R = 3 s(N)
# Perturbacao das consultas, em unidades de s(N):
ROT_DISP_S = 0.5  # deslocamento da rotacao no raio da caixa envolvente
TRANS_S = 0.5     # translacao
NOISE_S = 0.25    # desvio padrao do ruido gaussiano por eixo


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ply_header(path):
    with open(path, "rb") as f:
        head = f.read(8192)
    end = head.find(b"end_header\n")
    if end < 0:
        sys.exit(f"cabecalho PLY invalido: {path}")
    lines = head[:end].decode("ascii").splitlines()
    elems = {}
    for ln in lines:
        p = ln.split()
        if p and p[0] == "element":
            elems[p[1]] = int(p[2])
    return lines, end + len(b"end_header\n"), elems


def read_bunny_scan(path):
    lines, _, elems = ply_header(path)
    n = elems["vertex"]
    pts = np.loadtxt(path, skiprows=len(lines) + 1, max_rows=n, dtype=np.float64)
    assert pts.shape == (n, 3), pts.shape
    return pts


def read_bun_conf(path):
    poses = {}
    for ln in open(path):
        p = ln.split()
        if p and p[0] == "bmesh":
            t = np.array([float(x) for x in p[2:5]])
            q = np.array([float(x) for x in p[5:9]])  # (qi, qj, qk, qr)
            poses[p[1]] = (t, q)
    return poses


def quat_to_R(q):
    i, j, k, r = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (j * j + k * k), 2 * (i * j - k * r), 2 * (i * k + j * r)],
        [2 * (i * j + k * r), 1 - 2 * (i * i + k * k), 2 * (j * k - i * r)],
        [2 * (i * k - j * r), 2 * (j * k + i * r), 1 - 2 * (i * i + j * j)],
    ])


def nn_dist(a, b, exclude_self=False, chunk=1024):
    """Distancia de cada ponto de a ao vizinho mais proximo em b (forca bruta, float64)."""
    bb = (b * b).sum(1)
    out = np.empty(len(a))
    for i in range(0, len(a), chunk):
        x = a[i:i + chunk]
        d2 = (x * x).sum(1)[:, None] + bb[None, :] - 2.0 * (x @ b.T)
        if exclude_self:
            d2[np.arange(len(x)), np.arange(i, i + len(x))] = np.inf
        out[i:i + chunk] = np.sqrt(np.maximum(d2.min(1), 0.0))
    return out


def rodrigues(axis, theta):
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def write_soa(path, pts):
    tmp = path.with_suffix(path.suffix + ".tmp")
    np.ascontiguousarray(pts.T, dtype="<f4").tofile(tmp)
    os.replace(tmp, path)


def write_text(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def manifest_lines():
    return MANIFEST.read_text(encoding="utf-8").splitlines() if MANIFEST.exists() else []


def bin_entries():
    ent = {}
    for ln in manifest_lines():
        p = ln.split("\t")
        if len(p) >= 3 and p[0].startswith("bin/"):
            ent[p[0][4:]] = (int(p[1]), p[2])
    return ent


def up_to_date():
    ent = bin_entries()
    if not ent or "meta.csv" not in ent:
        return False
    for name, (size, digest) in ent.items():
        f = OUT / name
        if not f.exists() or f.stat().st_size != size or sha256(f) != digest:
            return False
    return True


def bunny():
    d = RAW / "bunny" / "data"
    p0 = read_bunny_scan(d / "bun000.ply")
    p45 = read_bunny_scan(d / "bun045.ply")
    poses = read_bun_conf(d / "bun.conf")
    t0, q0 = poses["bun000.ply"]
    assert np.allclose(t0, 0) and np.allclose(quat_to_R(q0), np.eye(3)), "bun000 nao e identidade"
    t45, q45 = poses["bun045.ply"]
    # Convencao do bun.conf (conferida em 10/11 contra as alternativas R p + t, R (p +- t), ...):
    # mundo = M p + t com M = transposta de quat_to_R(q).
    R45 = quat_to_R(q45).T
    s = float(np.median(nn_dist(p0, p0, exclude_self=True)))
    sub = p45[np.random.default_rng(SEED).choice(len(p45), 4000, replace=False)]
    dd = nn_dist(sub @ R45.T + t45, p0)
    frac = float(np.mean(dd < 3 * s))
    log(f"bunny: N={len(p0)} Q={len(p45)} s={s:.6g}; bun045 alinhado: mediana NN = {np.median(dd) / s:.2f} s, "
        f"{frac:.1%} a < 3 s do bun000")
    if frac < 0.5:
        sys.exit("convencao da pose do bun.conf nao confere; investigar")
    write_soa(OUT / "bunny_ref.bin", p0)
    write_soa(OUT / "bunny_qry.bin", p45 @ R45.T + t45)
    write_soa(OUT / "bun045_raw.bin", p45)
    pose = "# pose ground truth do bun045 (bun.conf): mundo = R * p_scan + t\n"
    pose += "R " + " ".join(f"{x:.17g}" for x in R45.ravel()) + "\n"
    pose += "t " + " ".join(f"{x:.17g}" for x in t45) + "\n"
    write_text(OUT / "bunny_pose.txt", pose)
    return [("bunny", 0, len(p0), len(p45), "bunny_ref.bin", "bunny_qry.bin", s, R_FACTOR * s)]


def lucy():
    path = RAW / "lucy.ply"
    _, off, elems = ply_header(path)
    nv, nf = elems["vertex"], elems["face"]
    v = np.fromfile(path, dtype=">f4", count=nv * 3, offset=off).reshape(nv, 3).astype(np.float64)
    faces = np.fromfile(path, dtype=[("n", "u1"), ("v", ">i4", (3,))], count=nf, offset=off + nv * 12)
    assert (faces["n"] == 3).all(), "face nao triangular"
    idx = faces["v"].astype(np.int64)
    del faces
    area = 0.0
    for i in range(0, nf, 1 << 22):
        f = idx[i:i + (1 << 22)]
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        area += 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    del idx
    lo, hi = v.min(0), v.max(0)
    center, rbox = 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))
    log(f"lucy: {nv} vertices, {nf} faces, area={area:.6g}, caixa {lo} .. {hi}")

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(nv)
    Q = 1 << Q_LOG2
    assert (1 << max(LUCY_K)) + Q <= nv
    base = v[perm[nv - Q:]]  # disjunta de todas as referencias
    axis, tdir = rng.normal(size=3), rng.normal(size=3)
    tdir /= np.linalg.norm(tdir)
    noise = rng.standard_normal((Q, 3))
    rows = []
    for k in LUCY_K:
        n = 1 << k
        s = float(np.sqrt(area / n))
        write_soa(OUT / f"lucy_ref_n{k}.bin", v[perm[:n]])
        Rm = rodrigues(axis, ROT_DISP_S * s / rbox)
        q = (base - center) @ Rm.T + center + TRANS_S * s * tdir + NOISE_S * s * noise
        write_soa(OUT / f"lucy_qry_n{k}.bin", q)
        rows.append(("lucy", k, n, Q, f"lucy_ref_n{k}.bin", f"lucy_qry_n{k}.bin", s, R_FACTOR * s))
        log(f"lucy N=2^{k}: s={s:.6g} R={R_FACTOR * s:.6g}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="regenera mesmo se o MANIFEST bater")
    args = ap.parse_args()
    if not args.force and up_to_date():
        log("data/bin confere com o MANIFEST; nada a fazer")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    rows = bunny() + lucy()
    meta = "dataset,K,N,Q,ref,qry,s,R\n" + "".join(
        f"{d},{k},{n},{q},{r},{qq},{s:.9g},{R:.9g}\n" for d, k, n, q, r, qq, s, R in rows)
    write_text(OUT / "meta.csv", meta)

    names = sorted(p.name for p in OUT.iterdir() if p.is_file() and not p.name.endswith(".tmp"))
    keep = [ln for ln in manifest_lines() if not ln.startswith("bin/")]
    new = [f"bin/{nm}\t{(OUT / nm).stat().st_size}\t{sha256(OUT / nm)}\tconvert.py (seed {SEED})" for nm in names]
    write_text(MANIFEST, "\n".join(keep + new) + "\n")
    log(f"ok: {len(names)} arquivos em data/bin; MANIFEST atualizado")


if __name__ == "__main__":
    main()
