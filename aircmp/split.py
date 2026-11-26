"""Divisao holdout 70/15/15 estratificada por classe, sem separar grupos, e despacho holdout/CV.

Os grupos (copias byte a byte, recortes da mesma foto-fonte e quase-duplicatas) sao indivisiveis: cada
grupo vai inteiro para treino, validacao ou teste. A alocacao e gulosa com metas por classe: os grupos
sao processados do maior para o menor (empates em ordem aleatoria com semente fixa) e cada um vai para a
particao que mais aproxima as contagens de cada classe das metas (proporcao x total da classe).
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import resolve_path
from .data_index import build_index, class_names, scan_files

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
SPLIT_COLS = ["path", "label", "class_idx", "domain", "group_id", "digest", "source_id", "split"]
METHOD = ("guloso com metas por classe: grupos indivisiveis do maior para o menor (empates em ordem "
          "aleatoria com semente fixa); cada grupo vai para a particao que minimiza a soma, sobre as classes "
          "do grupo, do erro quadratico relativo entre a contagem e a meta (proporcao x total da classe)")


# ----------------------------------------------------------------------------- identificacao
def holdout_signature(cfg: dict) -> str:
    sig = {"split": {"mode": "holdout", "ratios": cfg["split"]["ratios"], "seed": cfg["split"]["seed"]},
           "duplicates": cfg["duplicates"], "data": cfg["data"]}
    return hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:8]


def holdout_dir(cfg: dict) -> Path:
    r = cfg["split"]["ratios"]
    name = (f"holdout_{round(100 * r['train'])}-{round(100 * r['val'])}-{round(100 * r['test'])}"
            f"_seed{cfg['split']['seed']}_{holdout_signature(cfg)}")
    return resolve_path(cfg, "manifests_dir") / name


def manifest_dir_for(cfg: dict) -> Path:
    if cfg["split"]["mode"] == "holdout":
        return holdout_dir(cfg)
    from .folds import manifest_dir
    return manifest_dir(cfg)


def fingerprint_for(mdir: Path) -> str:
    """Impressao digital do conteudo de uma particao (caminho, rotulo, particao/fold e status)."""
    idx = pd.read_csv(mdir / "dataset_index.csv", keep_default_na=False)
    col = "split" if "split" in idx.columns else "fold"
    df = idx[["path", "label", col, "status"]].sort_values("path")
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- alocacao
def assign_holdout(index: pd.DataFrame, ratios: dict, seed: int) -> pd.Series:
    """Particao ('train'/'val'/'test') por arquivo; arquivos excluidos recebem ''."""
    out = pd.Series("", index=index.index, dtype=object)
    ok = index[index["status"] == "ok"]
    k = int(index["class_idx"].max()) + 1
    r = np.array([ratios[s] for s in SPLITS], dtype=float)
    tot = np.bincount(ok["class_idx"], minlength=k).astype(float)
    grp = ok.groupby("group_id")["class_idx"].apply(lambda s: np.bincount(s, minlength=k))
    gids = np.array(grp.index)
    vecs = np.stack(grp.to_numpy()).astype(float)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(gids)), -vecs.sum(1)))      # maior primeiro; empates aleatorios
    target = r[:, None] * tot[None, :]
    cur = np.zeros((3, k))
    safe_tot = np.where(tot > 0, tot, 1.0)
    assign = {}
    for i in order:
        v = vecs[i]
        nz = v > 0
        best, best_key = 0, None
        for s in range(3):
            before = ((cur[s, nz] - target[s, nz]) / safe_tot[nz]) ** 2
            after = ((cur[s, nz] + v[nz] - target[s, nz]) / safe_tot[nz]) ** 2
            key = (round(float((after - before).sum()), 12), -float((target[s] - cur[s]).sum() / target[s].sum()))
            if best_key is None or key < best_key:
                best, best_key = s, key
        cur[best] += v
        assign[gids[i]] = SPLITS[best]
    out.loc[ok.index] = ok["group_id"].map(assign).to_numpy()
    return out


def check_groups_per_class(index: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Cada classe precisa de grupos suficientes para aparecer em treino, validacao e teste."""
    ok = index[index["status"] == "ok"]
    stats = ok.groupby("label").agg(n_images=("path", "size"), n_groups=("group_id", "nunique"))
    need = max(3, int(cfg["data"].get("min_groups_per_class", 3)))
    stats["insuficiente"] = stats["n_groups"] < need
    if stats["insuficiente"].any():
        raise ValueError(f"Classes com menos de {need} grupos independentes (nao cabem em treino/validacao/teste):\n"
                         + stats[stats["insuficiente"]].to_string())
    return stats.sort_values("n_images")


def split_counts_table(index: pd.DataFrame, ratios: dict) -> pd.DataFrame:
    ok = index[index["status"] == "ok"]
    t = pd.crosstab(ok["label"], ok["split"]).reindex(columns=list(SPLITS), fill_value=0)
    t.loc["__TOTAL__"] = t.sum()
    t["total"] = t[list(SPLITS)].sum(axis=1)
    for s in SPLITS:
        t[f"pct_{s}"] = (100 * t[s] / t["total"]).round(3)
        t[f"desvio_imagens_{s}"] = (t[s] - ratios[s] * t["total"]).round(2)
    return t


# ----------------------------------------------------------------------------- escrita / leitura
def make_holdout(cfg: dict, workers: int = 16) -> Path:
    out = holdout_dir(cfg)
    if (out / "dataset_index.csv").exists():
        log.info("Particao holdout ja existe em %s - reutilizando (sem novo sorteio).", out)
        _check_dataset_unchanged(cfg, out)
        return out
    index, report = build_index(cfg, workers=workers)
    classes = class_names(cfg)
    groups = check_groups_per_class(index, cfg)
    ratios = {s: float(cfg["split"]["ratios"][s]) for s in SPLITS}
    index["split"] = assign_holdout(index, ratios, int(cfg["split"]["seed"]))
    out.mkdir(parents=True, exist_ok=True)
    index.to_csv(out / "dataset_index.csv", index=False)
    ok = index[index["status"] == "ok"]
    for s in SPLITS:
        ok[ok["split"] == s][SPLIT_COLS].sort_values("path").to_csv(out / f"{s}.csv", index=False)
    with open(out / "classes.json", "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=1)
    with open(out / "duplicates_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=str)
    groups.to_csv(out / "class_sizes.csv")
    split_counts_table(index, ratios).to_csv(out / "split_counts_by_class.csv")
    meta = {"mode": "holdout", "ratios": ratios, "seed": int(cfg["split"]["seed"]),
            "signature": holdout_signature(cfg), "fingerprint": fingerprint_for(out), "method": METHOD,
            "duplicates_cfg": cfg["duplicates"], "n_files_ok": int(len(ok)),
            "n_files_excluded": int((index["status"] != "ok").sum()),
            "n_per_split": {s: int((ok["split"] == s).sum()) for s in SPLITS}}
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    if cfg["duplicates"]["near_duplicates"].get("enabled"):
        near_duplicate_audit_holdout(cfg, out, workers=min(workers, 8))
    verification = verify_holdout(out)
    with open(out / "verification.json", "w", encoding="utf-8") as f:
        json.dump(verification, f, ensure_ascii=False, indent=1)
    if not verification["all_passed"]:
        raise RuntimeError(f"Verificacao da particao falhou: {out / 'verification.json'}")
    log.info("Particao holdout gravada em %s (%s)", out, meta["n_per_split"])
    return out


def _check_dataset_unchanged(cfg: dict, out: Path) -> None:
    current = set(scan_files(cfg)["path"])
    saved = set(pd.read_csv(out / "dataset_index.csv", usecols=["path"])["path"])
    if current != saved:
        raise RuntimeError(
            f"O conjunto de imagens mudou desde a criacao da particao ({len(current - saved)} novas, "
            f"{len(saved - current)} ausentes). A particao congelada nao corresponde mais aos dados; "
            f"mova {out} conscientemente se quiser refaze-la.")


def load_index_any(out: Path) -> pd.DataFrame:
    return pd.read_csv(out / "dataset_index.csv", keep_default_na=False, dtype={"source_id": str, "digest": str})


def load_split(out: Path) -> dict[str, pd.DataFrame]:
    return {s: pd.read_csv(out / f"{s}.csv", keep_default_na=False, dtype={"source_id": str, "digest": str})
            for s in SPLITS}


def load_classes_any(out: Path) -> list[str]:
    with open(out / "classes.json", encoding="utf-8") as f:
        return json.load(f)


def subset_parts(parts: dict[str, pd.DataFrame], per_class: dict | None, seed: int) -> dict[str, pd.DataFrame]:
    """Subamostra deterministica por classe (modo rapido). Mantem a separacao das particoes."""
    if not per_class:
        return parts
    out = {}
    for split, df in parts.items():
        n = per_class.get(split)
        if n is None:
            out[split] = df
            continue
        keep = [g.sample(n=min(n, len(g)), random_state=seed).index for _, g in df.groupby("label", sort=True)]
        out[split] = df.loc[np.concatenate(keep)].sort_values("path").reset_index(drop=True)
    return out


def minority_classes(mdir: Path, n: int) -> list[str]:
    """As n classes com menos imagens validas no conjunto (empates por nome) - regra pre-registrada."""
    idx = load_index_any(mdir)
    c = idx[idx["status"] == "ok"].groupby("label").size().reset_index(name="n")
    return list(c.sort_values(["n", "label"]).head(n)["label"])


# ----------------------------------------------------------------------------- verificacao
def verify_holdout(out: Path) -> dict:
    """Invariantes da particao holdout, verificadas por codigo."""
    index = load_index_any(out)
    classes = load_classes_any(out)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8")) if (out / "meta.json").exists() else {}
    ratios = meta.get("ratios", {"train": 0.70, "val": 0.15, "test": 0.15})
    ok = index[index["status"] == "ok"]
    checks: dict[str, dict] = {}

    def add(name, passed, detail=""):
        checks[name] = {"passed": bool(passed), "detail": detail}

    add("todos_validos_tem_particao", ok["split"].isin(SPLITS).all()
        and (index.loc[index["status"] != "ok", "split"] == "").all())
    add("caminhos_absolutos_existentes",
        all(Path(p).is_absolute() for p in ok["path"]) and all(Path(p).exists() for p in ok["path"].head(500)),
        "existencia conferida em amostra de 500 arquivos")
    add("caminhos_unicos", not index["path"].duplicated().any())
    add("todas_as_classes_com_imagens", ok["label"].nunique() == len(classes),
        f"{ok['label'].nunique()} rotulos de {len(classes)} classes")
    add("grupo_em_uma_unica_particao", (ok.groupby("group_id")["split"].nunique() == 1).all())
    add("hash_identico_em_uma_unica_particao", (ok.groupby("digest")["split"].nunique() == 1).all())
    src = ok[ok["source_id"] != ""]
    add("foto_fonte_em_uma_unica_particao", src.empty or (src.groupby("source_id")["split"].nunique() == 1).all())
    parts = load_split(out)
    sets = {s: set(df["path"]) for s, df in parts.items()}
    disjoint = not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(parts[a]["digest"]) & set(parts[b]["digest"]) or set(parts[a]["group_id"]) & set(parts[b]["group_id"]):
            disjoint = False
    add("particoes_disjuntas", disjoint, "por caminho, por hash de conteudo e por grupo")
    consistent = all(sets[s] == set(ok.loc[ok["split"] == s, "path"]) for s in SPLITS) \
        and set().union(*sets.values()) == set(ok["path"])
    add("arquivos_de_particao_iguais_ao_indice", consistent, "train/val/test.csv cobrem exatamente as imagens validas")
    add("todas_as_classes_em_treino_validacao_e_teste",
        all(parts[s]["label"].nunique() == len(classes) for s in SPLITS))
    pairs_f = out / "near_duplicate_pairs.csv"
    nd = meta.get("duplicates_cfg", {}).get("near_duplicates", {})
    if nd.get("enabled") and nd.get("action") == "group" and pairs_f.exists():
        pairs = pd.read_csv(pairs_f, usecols=["path_a", "path_b"])
        part_of = dict(zip(ok["path"], ok["split"]))
        pa, pb = pairs["path_a"].map(part_of), pairs["path_b"].map(part_of)
        valid = pa.notna() & pb.notna()
        add("quase_duplicatas_na_mesma_particao", (pa[valid] == pb[valid]).all(), f"{int(valid.sum())} pares dHash")
    n = len(ok)
    overall = {s: (ok["split"] == s).sum() / n for s in SPLITS}
    tol_all = max(0.005, len(classes) / n)   # 0,5 p.p.; em conjuntos pequenos, 1 imagem por classe
    add("proporcoes_gerais", all(abs(overall[s] - ratios[s]) <= tol_all for s in SPLITS),
        " / ".join(f"{s} {100 * overall[s]:.2f}%" for s in SPLITS) + f" (tolerancia {100 * tol_all:.2f} p.p.)")
    t = pd.crosstab(ok["label"], ok["split"]).reindex(columns=list(SPLITS), fill_value=0)
    tot = t.sum(axis=1)
    dev = pd.concat({s: (t[s] - ratios[s] * tot).abs() for s in SPLITS}, axis=1)
    tol = np.maximum(3.0, 0.01 * tot)
    worst = (dev.max(axis=1) / tot * 100).sort_values(ascending=False).head(4)
    add("proporcoes_por_classe", (dev.max(axis=1) <= tol).all(),
        "tolerancia max(3 imagens, 1% da classe); maiores desvios (p.p.): "
        + "; ".join(f"{c}: {v:.2f}" for c, v in worst.items()))
    return {"mode": "holdout", "checks": checks, "all_passed": all(c["passed"] for c in checks.values())}


def verify_any(out: Path) -> dict:
    if (out / "train.csv").exists():
        return verify_holdout(out)
    from .folds import verify_manifests
    return verify_manifests(out)


# ----------------------------------------------------------------------------- quase-duplicatas
def near_duplicate_audit_holdout(cfg: dict, out: Path, workers: int = 8) -> dict:
    """Pares de quase-duplicatas (dHash) e quantos cruzam particoes (0 quando action=group)."""
    from .data_index import near_duplicate_pairs
    idx = load_index_any(out)
    idx["mtime_ns"] = [Path(p).stat().st_mtime_ns for p in idx["path"]]
    pairs = near_duplicate_pairs(idx, cfg, workers=workers)
    rows = [{"path_a": idx.path.iat[i], "path_b": idx.path.iat[j], "hamming": d,
             "label_a": idx.label.iat[i], "label_b": idx.label.iat[j],
             "split_a": idx.split.iat[i], "split_b": idx.split.iat[j],
             "same_group": bool(idx.group_id.iat[i] == idx.group_id.iat[j]),
             "identical_bytes": bool(idx.digest.iat[i] == idx.digest.iat[j])} for i, j, d in pairs]
    df = pd.DataFrame(rows, columns=["path_a", "path_b", "hamming", "label_a", "label_b", "split_a", "split_b",
                                     "same_group", "identical_bytes"])
    df.to_csv(out / "near_duplicate_pairs.csv", index=False)
    cross = df[(df.split_a != df.split_b) & (df.split_a != "") & (df.split_b != "")]
    nd = cfg["duplicates"]["near_duplicates"]
    summary = {"method": f"dHash {nd['hash_size']}x{nd['hash_size']} (64 bits), Hamming <= {nd['max_hamming']}",
               "n_pairs": int(len(df)), "pairs_identical_bytes": int(df.identical_bytes.sum()),
               "pairs_same_group": int(df.same_group.sum()), "pairs_cross_partition": int(len(cross)),
               "pairs_test_train": int((((cross.split_a == "test") & (cross.split_b == "train"))
                                        | ((cross.split_a == "train") & (cross.split_b == "test"))).sum())}
    with open(out / "near_duplicates_audit.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    return summary


# ----------------------------------------------------------------------------- despacho holdout / CV
def make_split(cfg: dict, workers: int = 16) -> Path:
    if cfg["split"]["mode"] == "holdout":
        return make_holdout(cfg, workers=workers)
    from .folds import make_folds
    return make_folds(cfg, workers=workers)


def require_split(cfg: dict) -> Path:
    mdir = manifest_dir_for(cfg)
    if not (mdir / "dataset_index.csv").exists():
        raise FileNotFoundError(f"Particao nao encontrada em {mdir}. Rode antes: python -m aircmp make-split")
    return mdir


def partitions(cfg: dict, mdir: Path, rounds: list[int] | None = None):
    """Gera (run_id, particoes, semente, info) de cada treino a executar."""
    if cfg["split"]["mode"] == "holdout":
        seed = int(cfg["seed"])
        parts = subset_parts(load_split(mdir), cfg.get("subset_per_class"), seed)
        yield "holdout", parts, seed, {"partition": "holdout"}
        return
    from .folds import load_round, round_roles, subset_round
    k = cfg["cv"]["n_folds"]
    for r in rounds if rounds is not None else cfg["cv"]["rounds"]:
        roles = round_roles(r, k)
        parts = subset_round(load_round(mdir, r), cfg.get("subset_per_class"), cfg["seed"], r)
        yield f"fold_{r}", parts, int(cfg["seed"]) + r, {"partition": "cv", "fold": r, "test_fold": roles["test"],
                                                         "val_fold": roles["val"], "train_folds": roles["train"]}
