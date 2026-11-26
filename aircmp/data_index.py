"""Indexacao das imagens originais: rotulos, hashes de conteudo, grupos de duplicatas e conflitos.

As imagens NUNCA sao copiadas, movidas ou alteradas: apenas lidas.
"""
from __future__ import annotations

import hashlib
import io
import logging
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import resolve_path

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- varredura
def class_names(cfg: dict) -> list[str]:
    mil = resolve_path(cfg, "military_dir")
    commercial = cfg["data"]["commercial_label"]
    names = sorted((d.name for d in mil.iterdir() if d.is_dir()), key=str.lower)
    if commercial in names:
        raise ValueError(f"Ha uma pasta militar com o nome reservado '{commercial}'")
    return names + [commercial]


def scan_files(cfg: dict) -> pd.DataFrame:
    exts = {e.lower() for e in cfg["data"]["image_extensions"]}
    mil = resolve_path(cfg, "military_dir")
    com = resolve_path(cfg, "commercial_dir")
    rows = []
    for d in sorted((p for p in mil.iterdir() if p.is_dir()), key=lambda p: p.name.lower()):
        nested = [p for p in d.iterdir() if p.is_dir()]
        if nested:
            log.warning("Subpastas aninhadas em %s serao ignoradas: %s", d, [p.name for p in nested][:5])
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix.lower() in exts:
                rows.append((str(f.resolve()), d.name, "military"))
    for f in sorted(com.iterdir()):
        if f.is_file() and f.suffix.lower() in exts:
            rows.append((str(f.resolve()), cfg["data"]["commercial_label"], "commercial"))
    df = pd.DataFrame(rows, columns=["path", "label", "domain"])
    names = class_names(cfg)
    df["class_idx"] = df["label"].map({n: i for i, n in enumerate(names)}).astype(int)
    expected = cfg["data"].get("expected_num_classes")
    found = df["label"].nunique()
    if expected and found != expected:
        raise ValueError(f"Esperadas {expected} classes, encontradas {found}")
    return df


# ----------------------------------------------------------------------------- hashes
def _hash_and_verify(args):
    path, algo, verify = args
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        return path, None, -1, f"leitura falhou: {e}"
    digest = hashlib.new(algo, data).hexdigest()
    err = ""
    if verify:
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
        except Exception as e:  # noqa: BLE001 - qualquer falha de decodificacao invalida o arquivo
            err = f"imagem invalida: {type(e).__name__}: {e}"
    return path, digest, len(data), err


def compute_hashes(df: pd.DataFrame, cfg: dict, workers: int = 16) -> pd.DataFrame:
    """SHA-256 (configuravel) do conteudo de cada arquivo, com cache por (caminho, tamanho, mtime)."""
    algo = cfg["duplicates"]["hash_algorithm"]
    verify = bool(cfg["data"].get("verify_images", True))
    cache_dir = resolve_path(cfg, "cache_dir")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"file_hashes_{algo}.csv"
    stats = [Path(p).stat() for p in df["path"]]
    df = df.copy()
    df["size_bytes"] = [s.st_size for s in stats]
    df["mtime_ns"] = [s.st_mtime_ns for s in stats]
    cached = {}
    if cache_file.exists():
        c = pd.read_csv(cache_file, keep_default_na=False)
        if {"verified"}.issubset(c.columns):
            for r in c.itertuples(index=False):
                cached[(r.path, int(r.size_bytes), int(r.mtime_ns))] = (r.digest, r.error, bool(r.verified))
    digests, errors, todo = [None] * len(df), [""] * len(df), []
    for i, r in enumerate(df.itertuples(index=False)):
        hit = cached.get((r.path, r.size_bytes, r.mtime_ns))
        if hit and (hit[2] or not verify):
            digests[i], errors[i] = hit[0], hit[1]
        else:
            todo.append(i)
    log.info("Hashes: %d em cache, %d a calcular (%s, verify=%s)", len(df) - len(todo), len(todo), algo, verify)
    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for k, (path, digest, _, err) in enumerate(
                    ex.map(_hash_and_verify, [(df["path"].iat[i], algo, verify) for i in todo], chunksize=64)):
                i = todo[k]
                digests[i], errors[i] = digest or "", err
                if (k + 1) % 5000 == 0:
                    log.info("  %d/%d arquivos processados", k + 1, len(todo))
    df["digest"] = digests
    df["read_error"] = errors
    out = df[["path", "size_bytes", "mtime_ns", "digest"]].copy()
    out["error"] = errors
    out["verified"] = verify
    out.to_csv(cache_file, index=False)
    return df


# ----------------------------------------------------------------------------- quase-duplicatas
def _dhash(args):
    path, size = args
    try:
        with Image.open(path) as im:
            im.draft("L", (size * 8, size * 8))
            im = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
            a = np.asarray(im, dtype=np.int16)
        bits = (a[:, 1:] > a[:, :-1]).flatten()
        return path, int("".join("1" if b else "0" for b in bits), 2)
    except Exception:  # noqa: BLE001
        return path, None


def near_duplicate_pairs(df: pd.DataFrame, cfg: dict, workers: int = 8) -> list[tuple[int, int, int]]:
    """Pares (i, j, distancia) com dHash a no maximo `max_hamming` bits.

    Busca por bandas (principio da casa dos pombos): divide o hash em max_hamming+1 bandas;
    dois hashes a distancia <= max_hamming coincidem em pelo menos uma banda.
    """
    nd = cfg["duplicates"]["near_duplicates"]
    size, max_h = int(nd["hash_size"]), int(nd["max_hamming"])
    nbits = size * size
    cache_file = resolve_path(cfg, "cache_dir") / f"dhash_{size}.csv"
    cached = {}
    if cache_file.exists():
        c = pd.read_csv(cache_file, dtype={"dhash": str})
        cached = {(r.path, int(r.mtime_ns)): r.dhash for r in c.itertuples(index=False)}
    hashes = [None] * len(df)
    todo = []
    for i, r in enumerate(df.itertuples(index=False)):
        h = cached.get((r.path, int(r.mtime_ns)))
        if isinstance(h, str) and h:
            hashes[i] = int(h, 16)
        else:
            todo.append(i)
    log.info("dHash: %d em cache, %d a calcular", len(df) - len(todo), len(todo))
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for k, (_, h) in enumerate(ex.map(_dhash, [(df["path"].iat[i], size) for i in todo], chunksize=128)):
                hashes[todo[k]] = h
    pd.DataFrame({"path": df["path"], "mtime_ns": df["mtime_ns"],
                  "dhash": [format(h, "x") if h is not None else "" for h in hashes]}).to_csv(cache_file, index=False)

    nbands = max_h + 1
    band_bits = [nbits // nbands + (1 if b < nbits % nbands else 0) for b in range(nbands)]
    pairs = set()
    for b in range(nbands):
        shift = sum(band_bits[b + 1:])
        mask = (1 << band_bits[b]) - 1
        buckets = defaultdict(list)
        for i, h in enumerate(hashes):
            if h is not None:
                buckets[(h >> shift) & mask].append(i)
        for members in buckets.values():
            if len(members) < 2 or len(members) > 2000:  # buckets gigantes = imagens quase uniformes
                continue
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    i, j = members[x], members[y]
                    d = bin(hashes[i] ^ hashes[j]).count("1")
                    if d <= max_h:
                        pairs.add((i, j, d))
    return sorted(pairs)


# ----------------------------------------------------------------------------- agrupamento
class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_index(cfg: dict, workers: int = 16) -> tuple[pd.DataFrame, dict]:
    """Retorna (indice de arquivos, relatorio de duplicatas/conflitos)."""
    df = scan_files(cfg)
    log.info("Arquivos encontrados: %d (%d classes)", len(df), df["label"].nunique())
    df = compute_hashes(df, cfg, workers=workers)
    df = df.sort_values("path").reset_index(drop=True)
    dcfg = cfg["duplicates"]
    report: dict = {"n_files_scanned": int(len(df))}

    # Arquivos ilegiveis/corrompidos
    df["status"] = "ok"
    df["exclude_reason"] = ""
    bad = df["read_error"] != ""
    df.loc[bad, ["status", "exclude_reason"]] = ["excluded", "arquivo_invalido"]
    report["invalid_files"] = df.loc[bad, ["path", "label", "read_error"]].to_dict("records")

    # Foto-fonte (recortes <md5>_<k>)
    df["source_id"] = ""
    sp = dcfg.get("source_photo_grouping", {})
    if sp.get("enabled"):
        rx = re.compile(sp["regex"])
        stems = [Path(p).stem for p in df["path"]]
        df["source_id"] = [(m.group("source") if (m := rx.match(s)) else "") for s in stems]

    # Duplicatas exatas e conflitos de rotulo
    by_digest = df[df["status"] == "ok"].groupby("digest")
    dup_sets, conflicts = [], []
    for digest, g in by_digest:
        if len(g) < 2:
            continue
        labels = sorted(g["label"].unique())
        entry = {"digest": digest, "n_files": int(len(g)), "labels": labels, "paths": list(g["path"])}
        dup_sets.append(entry)
        if len(labels) > 1:
            conflicts.append(entry)
            policy = dcfg["conflict_policy"]
            if policy == "exclude":
                df.loc[g.index, ["status", "exclude_reason"]] = ["excluded", "conflito_rotulo_duplicata"]
            elif policy == "majority":
                counts = g["label"].value_counts()
                if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
                    df.loc[g.index, ["status", "exclude_reason"]] = ["excluded", "conflito_rotulo_empate"]
                else:
                    drop = g.index[g["label"] != counts.index[0]]
                    df.loc[drop, ["status", "exclude_reason"]] = ["excluded", "conflito_rotulo_minoritario"]
    if dcfg["same_label_policy"] == "keep_one":
        ok = df[df["status"] == "ok"]
        dupe_mask = ok.duplicated(subset=["digest", "label"], keep="first")
        df.loc[ok.index[dupe_mask], ["status", "exclude_reason"]] = ["excluded", "duplicata_mesmo_rotulo"]
    report["exact_duplicate_sets"] = len(dup_sets)
    report["files_in_exact_duplicate_sets"] = int(sum(d["n_files"] for d in dup_sets))
    report["exact_duplicate_sets_cross_class"] = len(conflicts)
    report["conflict_policy"] = dcfg["conflict_policy"]
    report["same_label_policy"] = dcfg["same_label_policy"]
    report["conflicts"] = conflicts
    report["duplicate_sets_same_label"] = [d for d in dup_sets if len(d["labels"]) == 1]

    # Uniao: mesmo hash, mesma foto-fonte e (opcional) quase-duplicatas
    uf = UnionFind(len(df))
    for _, idx in df.groupby("digest").groups.items():
        idx = list(idx)
        for j in idx[1:]:
            uf.union(idx[0], j)
    n_source_multi = 0
    if sp.get("enabled"):
        for sid, idx in df[df["source_id"] != ""].groupby("source_id").groups.items():
            idx = list(idx)
            if len(idx) > 1:
                n_source_multi += 1
            for j in idx[1:]:
                uf.union(idx[0], j)
    report["source_photo_grouping"] = bool(sp.get("enabled"))
    report["source_photos_with_multiple_crops"] = n_source_multi
    src = df[df["source_id"] != ""].groupby("source_id")["label"].nunique()
    report["source_photos_spanning_multiple_classes"] = int((src > 1).sum())

    nd = dcfg.get("near_duplicates", {})
    report["near_duplicates_enabled"] = bool(nd.get("enabled"))
    if nd.get("enabled"):
        pairs = near_duplicate_pairs(df, cfg, workers=min(workers, 8))
        new_links = 0
        for i, j, _ in pairs:
            if uf.find(i) != uf.find(j):
                new_links += 1
                if nd.get("action") == "group":
                    uf.union(i, j)
        report["near_duplicate_pairs"] = len(pairs)
        report["near_duplicate_pairs_not_already_grouped"] = new_links
        report["near_duplicate_pairs_cross_class"] = int(sum(df["label"].iat[i] != df["label"].iat[j]
                                                             for i, j, _ in pairs))
        report["near_duplicate_action"] = nd.get("action")
        report["near_duplicate_examples"] = [
            {"a": df["path"].iat[i], "b": df["path"].iat[j], "hamming": d,
             "label_a": df["label"].iat[i], "label_b": df["label"].iat[j]} for i, j, d in pairs[:200]]

    roots = [uf.find(i) for i in range(len(df))]
    # group_id deterministico: ordem do primeiro caminho (df ja esta ordenado por caminho)
    first_seen: dict[int, int] = {}
    for r in roots:
        first_seen.setdefault(r, len(first_seen))
    df["group_id"] = [first_seen[r] for r in roots]
    gsize = df.groupby("group_id")["path"].transform("size")
    df["group_size"] = gsize
    df["n_exact_copies"] = df.groupby("digest")["path"].transform("size")
    sizes = df.groupby("group_id").size()
    report["n_groups"] = int(len(sizes))
    report["groups_with_more_than_one_file"] = int((sizes > 1).sum())
    report["largest_group_size"] = int(sizes.max())
    report["n_files_excluded"] = int((df["status"] != "ok").sum())
    report["excluded_by_reason"] = df.loc[df["status"] != "ok", "exclude_reason"].value_counts().to_dict()
    return df.drop(columns=["mtime_ns"]), report
