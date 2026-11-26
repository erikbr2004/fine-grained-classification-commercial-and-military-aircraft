"""Particao global estratificada por grupos em K folds, rodadas circulares e manifests persistentes.

Rodada r (0..K-1): teste = fold r ; validacao = fold (r+1) mod K ; treino = os outros K-2 folds.
Cada imagem aparece em teste exatamente uma vez e em validacao exatamente uma vez (em rodadas
diferentes) ao longo das K rodadas.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import resolve_path
from .data_index import build_index, class_names, scan_files

log = logging.getLogger(__name__)

MANIFEST_COLS = ["path", "label", "class_idx", "domain", "group_id", "digest", "source_id", "fold"]


# ----------------------------------------------------------------------------- identificacao
def folds_signature(cfg: dict) -> str:
    sig = {"n_folds": cfg["cv"]["n_folds"], "seed": cfg["cv"]["seed"],
           "duplicates": cfg["duplicates"], "data": cfg["data"]}
    return hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:8]


def manifest_dir(cfg: dict) -> Path:
    name = f"folds_k{cfg['cv']['n_folds']}_seed{cfg['cv']['seed']}_{folds_signature(cfg)}"
    return resolve_path(cfg, "manifests_dir") / name


def round_roles(r: int, k: int) -> dict:
    return {"test": r % k, "val": (r + 1) % k, "train": [f for f in range(k) if f not in (r % k, (r + 1) % k)]}


# ----------------------------------------------------------------------------- particao
def assign_folds(index: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    """Fold por arquivo via StratifiedGroupKFold (scikit-learn).

    Os grupos (duplicatas exatas + foto-fonte [+ quase-duplicatas]) sao indivisiveis; o algoritmo
    aloca cada grupo ao fold que minimiza o desvio-padrao das proporcoes por classe entre folds.
    Arquivos excluidos recebem fold = -1.
    """
    fold = pd.Series(-1, index=index.index, dtype=int)
    ok = index[index["status"] == "ok"]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    X = np.zeros((len(ok), 1))
    for f, (_, test_idx) in enumerate(sgkf.split(X, ok["class_idx"].to_numpy(), ok["group_id"].to_numpy())):
        fold.loc[ok.index[test_idx]] = f
    return fold


def check_small_classes(index: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    ok = index[index["status"] == "ok"]
    stats = ok.groupby("label").agg(n_images=("path", "size"), n_groups=("group_id", "nunique"))
    stats["expected_per_fold"] = stats["n_images"] / cfg["cv"]["n_folds"]
    stats["small"] = stats["n_groups"] < max(cfg["cv"]["n_folds"], cfg["data"]["min_groups_per_class"])
    if stats["small"].any():
        raise ValueError("Classes com grupos insuficientes para aparecer em todos os folds:\n"
                         + stats[stats["small"]].to_string())
    return stats.sort_values("n_images")


# ----------------------------------------------------------------------------- estatisticas
def split_counts(index: pd.DataFrame, n_folds: int, classes: list[str]) -> pd.DataFrame:
    """Contagens e percentuais efetivos por rodada x classe x particao."""
    ok = index[index["status"] == "ok"]
    rows = []
    for r in range(n_folds):
        roles = round_roles(r, n_folds)
        for cls in classes + ["__TOTAL__"]:
            sub = ok if cls == "__TOTAL__" else ok[ok["label"] == cls]
            n = len(sub)
            n_test = int((sub["fold"] == roles["test"]).sum())
            n_val = int((sub["fold"] == roles["val"]).sum())
            n_train = n - n_test - n_val
            rows.append({"round": r, "test_fold": roles["test"], "val_fold": roles["val"], "label": cls,
                         "n_total": n, "n_train": n_train, "n_val": n_val, "n_test": n_test,
                         "pct_train": 100 * n_train / n, "pct_val": 100 * n_val / n,
                         "pct_test": 100 * n_test / n})
    return pd.DataFrame(rows)


def fold_class_table(index: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    ok = index[index["status"] == "ok"]
    t = pd.crosstab(ok["label"], ok["fold"]).reindex(columns=range(n_folds), fill_value=0)
    t.columns = [f"fold_{c}" for c in t.columns]
    t["total"] = t.sum(axis=1)
    exp = t["total"] / n_folds
    dev = t[[f"fold_{c}" for c in range(n_folds)]].sub(exp, axis=0)
    t["max_abs_dev"] = dev.abs().max(axis=1).round(2)
    t["max_rel_dev_pct"] = (100 * dev.abs().max(axis=1) / exp).round(2)
    return t


# ----------------------------------------------------------------------------- escrita / leitura
def make_folds(cfg: dict, force: bool = False, workers: int = 16) -> Path:
    out = manifest_dir(cfg)
    if (out / "dataset_index.csv").exists() and not force:
        log.info("Manifests ja existem em %s - reutilizando (sem novo sorteio).", out)
        _check_dataset_unchanged(cfg, out)
        return out
    if out.exists() and force:
        raise FileExistsError(f"{out} ja existe. Para refazer, mova/renomeie a pasta manualmente "
                              "(protecao contra sobrescrita de manifests usados em resultados).")
    index, report = build_index(cfg, workers=workers)
    classes = class_names(cfg)
    small = check_small_classes(index, cfg)
    index["fold"] = assign_folds(index, cfg["cv"]["n_folds"], cfg["cv"]["seed"])
    out.mkdir(parents=True, exist_ok=True)

    index.to_csv(out / "dataset_index.csv", index=False)
    k = cfg["cv"]["n_folds"]
    ok = index[index["status"] == "ok"]
    for r in range(k):
        roles = round_roles(r, k)
        rdir = out / f"round_{r}"
        rdir.mkdir(exist_ok=True)
        for split, folds in (("train", roles["train"]), ("val", [roles["val"]]), ("test", [roles["test"]])):
            part = ok[ok["fold"].isin(folds)][MANIFEST_COLS].copy()
            part["split"] = split
            part["round"] = r
            part.to_csv(rdir / f"{split}.csv", index=False)
    with open(out / "classes.json", "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=1)
    with open(out / "duplicates_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=str)
    small.to_csv(out / "class_sizes.csv")
    split_counts(index, k, classes).to_csv(out / "split_counts_by_round_class.csv", index=False)
    fold_class_table(index, k).to_csv(out / "fold_class_counts.csv")
    meta = {"n_folds": k, "seed": cfg["cv"]["seed"], "signature": folds_signature(cfg),
            "fingerprint": manifest_fingerprint(out), "duplicates_cfg": cfg["duplicates"],
            "n_files_ok": int(len(ok)), "n_files_excluded": int((index["status"] != "ok").sum()),
            "method": "sklearn.model_selection.StratifiedGroupKFold(shuffle=True)"}
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    if cfg["duplicates"]["near_duplicates"].get("enabled"):
        near_duplicate_audit(cfg, workers=min(workers, 8))   # grava near_duplicate_pairs.csv (usa cache)
    verification = verify_manifests(out)
    with open(out / "verification.json", "w", encoding="utf-8") as f:
        json.dump(verification, f, ensure_ascii=False, indent=1)
    if not verification["all_passed"]:
        raise RuntimeError(f"Verificacao dos manifests falhou: {out / 'verification.json'}")
    log.info("Manifests gravados em %s", out)
    return out


def _check_dataset_unchanged(cfg: dict, out: Path) -> None:
    current = set(scan_files(cfg)["path"])
    saved = set(pd.read_csv(out / "dataset_index.csv", usecols=["path"])["path"])
    if current != saved:
        raise RuntimeError(
            f"O conjunto de imagens mudou desde a criacao dos manifests ({len(current - saved)} novas, "
            f"{len(saved - current)} ausentes). Use outro cv.seed/config ou mova {out} para refazer.")


def manifest_fingerprint(out: Path) -> str:
    df = pd.read_csv(out / "dataset_index.csv", usecols=["path", "label", "fold", "status"])
    df = df.sort_values("path")
    blob = df.to_csv(index=False).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def load_index(out: Path) -> pd.DataFrame:
    return pd.read_csv(out / "dataset_index.csv", keep_default_na=False,
                       dtype={"source_id": str, "digest": str})


def load_round(out: Path, r: int) -> dict[str, pd.DataFrame]:
    return {s: pd.read_csv(out / f"round_{r}" / f"{s}.csv", keep_default_na=False,
                           dtype={"source_id": str, "digest": str})
            for s in ("train", "val", "test")}


def load_classes(out: Path) -> list[str]:
    with open(out / "classes.json", encoding="utf-8") as f:
        return json.load(f)


def subset_round(parts: dict[str, pd.DataFrame], per_class: dict | None, seed: int, r: int):
    """Subamostra deterministica por classe (modo rapido). Mantem a separacao dos manifests."""
    if not per_class:
        return parts
    out = {}
    for split, df in parts.items():
        n = per_class.get(split)
        if n is None:
            out[split] = df
            continue
        keep = [g.sample(n=min(n, len(g)), random_state=seed + 1000 * r).index
                for _, g in df.groupby("label", sort=True)]
        out[split] = df.loc[np.concatenate(keep)].sort_values("path").reset_index(drop=True)
    return out


# ----------------------------------------------------------------------------- verificacao
def verify_manifests(out: Path) -> dict:
    """Verifica por codigo as invariantes de separacao/estratificacao. Retorna dict com resultados."""
    index = load_index(out)
    classes = load_classes(out)
    k = int(index.loc[index["status"] == "ok", "fold"].max()) + 1
    ok = index[index["status"] == "ok"]
    checks: dict[str, dict] = {}

    def add(name, passed, detail=""):
        checks[name] = {"passed": bool(passed), "detail": detail}

    add("todos_ok_tem_fold", (ok["fold"] >= 0).all() and (index.loc[index["status"] != "ok", "fold"] == -1).all())
    add("caminhos_absolutos_existentes",
        all(Path(p).is_absolute() for p in ok["path"]) and all(Path(p).exists() for p in ok["path"].head(500)),
        "existencia conferida em amostra de 500 arquivos")
    add("caminhos_unicos", not index["path"].duplicated().any())
    add("todas_as_classes_com_imagens", ok["label"].nunique() == len(classes), f"{ok['label'].nunique()} rotulos de {len(classes)} classes")
    add("grupo_em_um_unico_fold", (ok.groupby("group_id")["fold"].nunique() == 1).all())
    add("hash_identico_em_um_unico_fold", (ok.groupby("digest")["fold"].nunique() == 1).all())
    src = ok[ok["source_id"] != ""]
    add("foto_fonte_em_um_unico_fold", src.empty or (src.groupby("source_id")["fold"].nunique() == 1).all())
    per_fold = ok.groupby("fold")["label"].nunique()
    add("todas_classes_em_todos_folds", (per_fold == len(classes)).all() and len(per_fold) == k,
        f"min classes por fold = {int(per_fold.min())}")

    test_count = pd.Series(0, index=ok["path"])
    val_count = pd.Series(0, index=ok["path"])
    disjoint, val_test_same_round, all_classes_splits = True, False, True
    for r in range(k):
        parts = load_round(out, r)
        sets = {s: set(df["path"]) for s, df in parts.items()}
        if sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]:
            disjoint = False
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            if set(parts[a]["digest"]) & set(parts[b]["digest"]) or \
               set(parts[a]["group_id"]) & set(parts[b]["group_id"]):
                disjoint = False
        if sets["val"] & sets["test"]:
            val_test_same_round = True
        if sum(len(s) for s in sets.values()) != len(ok) or set().union(*sets.values()) != set(ok["path"]):
            disjoint = False
        for s, df in parts.items():
            if df["label"].nunique() != len(classes):
                all_classes_splits = False
        test_count.loc[parts["test"]["path"]] += 1
        val_count.loc[parts["val"]["path"]] += 1
    add("rodada_sem_compartilhamento_treino_val_teste", disjoint,
        "por caminho, por hash de conteudo e por grupo; cada rodada cobre todas as imagens validas")
    add("teste_exatamente_uma_vez", (test_count == 1).all())
    add("validacao_exatamente_uma_vez", (val_count == 1).all())
    add("nunca_val_e_teste_na_mesma_rodada", not val_test_same_round)
    add("todas_classes_em_treino_val_teste_de_cada_rodada", all_classes_splits)

    meta_f = out / "meta.json"
    nd_cfg = json.loads(meta_f.read_text(encoding="utf-8"))["duplicates_cfg"]["near_duplicates"]         if meta_f.exists() else {}
    pairs_f = out / "near_duplicate_pairs.csv"
    if nd_cfg.get("enabled") and nd_cfg.get("action") == "group" and pairs_f.exists():
        pairs = pd.read_csv(pairs_f, usecols=["path_a", "path_b"])
        fold_of = dict(zip(index["path"], index["fold"]))
        fa, fb = pairs["path_a"].map(fold_of), pairs["path_b"].map(fold_of)
        valid = (fa >= 0) & (fb >= 0)
        add("quase_duplicatas_no_mesmo_fold", (fa[valid] == fb[valid]).all(),
            f"{int(valid.sum())} pares dHash verificados")

    t = fold_class_table(index, k)
    worst = t.sort_values("max_rel_dev_pct", ascending=False).head(5)
    # Tolerancia: desvio absoluto maximo por classe <= max(3 imagens, 15% do esperado por fold)
    # ou <= tamanho do maior grupo da classe (grupos sao indivisiveis).
    max_group = ok.groupby(["label", "group_id"]).size().groupby("label").max()
    tol = np.maximum(np.maximum(3, 0.15 * t["total"] / k), max_group.reindex(t.index).fillna(1))
    add("estratificacao_por_classe", (t["max_abs_dev"] <= tol).all(),
        "piores classes (desvio relativo % do esperado por fold): "
        + "; ".join(f"{i}: {v}%" for i, v in worst["max_rel_dev_pct"].items()))
    return {"n_folds": k, "checks": checks, "all_passed": all(c["passed"] for c in checks.values())}


# ----------------------------------------------------------------------------- auditoria de quase-duplicatas
def near_duplicate_audit(cfg: dict, workers: int = 8) -> dict:
    """Diagnostico (nao altera os manifests): pares de quase-duplicatas por dHash e quantos cruzam folds.

    Para que quase-duplicatas passem a ser agrupadas no mesmo fold, use
    duplicates.near_duplicates.enabled=true e action=group (gera NOVOS manifests, com outra assinatura).
    """
    from .data_index import near_duplicate_pairs
    mdir = manifest_dir(cfg)
    idx = load_index(mdir)
    idx["mtime_ns"] = [Path(p).stat().st_mtime_ns for p in idx["path"]]
    pairs = near_duplicate_pairs(idx, cfg, workers=workers)
    rows = [{"path_a": idx.path.iat[i], "path_b": idx.path.iat[j], "hamming": d,
             "label_a": idx.label.iat[i], "label_b": idx.label.iat[j],
             "fold_a": int(idx.fold.iat[i]), "fold_b": int(idx.fold.iat[j]),
             "same_group": bool(idx.group_id.iat[i] == idx.group_id.iat[j]),
             "identical_bytes": bool(idx.digest.iat[i] == idx.digest.iat[j])} for i, j, d in pairs]
    df = pd.DataFrame(rows, columns=["path_a", "path_b", "hamming", "label_a", "label_b", "fold_a", "fold_b",
                                     "same_group", "identical_bytes"])
    df.to_csv(mdir / "near_duplicate_pairs.csv", index=False)
    k = cfg["cv"]["n_folds"]
    cross = df[(df.fold_a != df.fold_b) & (df.fold_a >= 0) & (df.fold_b >= 0)]
    per_round = []
    for r in range(k):
        ro = round_roles(r, k)
        tr = set(ro["train"])
        t_tr = ((cross.fold_a == ro["test"]) & cross.fold_b.isin(tr)) | ((cross.fold_b == ro["test"]) & cross.fold_a.isin(tr))
        v_tr = ((cross.fold_a == ro["val"]) & cross.fold_b.isin(tr)) | ((cross.fold_b == ro["val"]) & cross.fold_a.isin(tr))
        t_imgs = set(cross.loc[t_tr & (cross.fold_a == ro["test"]), "path_a"]) | \
            set(cross.loc[t_tr & (cross.fold_b == ro["test"]), "path_b"])
        n_test = int(((idx.fold == ro["test"]) & (idx.status == "ok")).sum())
        per_round.append({"round": r, "pairs_test_train": int(t_tr.sum()), "pairs_val_train": int(v_tr.sum()),
                          "test_images_with_near_dup_in_train": len(t_imgs),
                          "pct_test_images_affected": 100 * len(t_imgs) / n_test})
    nd = cfg["duplicates"]["near_duplicates"]
    summary = {"method": f"dHash {nd['hash_size']}x{nd['hash_size']} (64 bits), distancia de Hamming <= {nd['max_hamming']}",
               "n_pairs": int(len(df)), "pairs_identical_bytes": int(df.identical_bytes.sum()),
               "pairs_already_same_group": int(df.same_group.sum()),
               "pairs_cross_fold": int(len(cross)), "pairs_cross_fold_cross_class": int((cross.label_a != cross.label_b).sum()),
               "per_round": per_round,
               "note": "Pares com hash perceptual proximo nao sao necessariamente a mesma foto (falsos positivos "
                       "possiveis em imagens simples/uniformes); inspecione near_duplicate_pairs.csv."}
    with open(mdir / "near_duplicates_audit.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    return summary
