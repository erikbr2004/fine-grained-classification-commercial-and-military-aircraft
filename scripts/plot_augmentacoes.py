"""Exemplos de data augmentation para o documento: aplica a uma imagem escolhida o pipeline de TREINO de cada
configuracao da Fase 2 (DA1-DA6) e mostra o resultado ao lado da entrada sem aumento (DA0), exatamente como o
modelo ve a imagem (224 x 224 px, depois do letterbox). Usa o proprio codigo do treino (build_transforms + presets
do config.yaml); o DA6 segue protocol.selected_augment_presets.

Gera, em <saida>/<classe>_<nome-da-imagem>/:
  1. augmentacoes.png / .pdf - grade: uma linha por configuracao; 1a coluna = DA0; demais = sorteios
  2. individuais/            - cada imagem 224 x 224 em PNG (DA0.png, DA1_1.png, ...), para montar subfiguras
  3. LEGENDA.txt             - sugestao de legenda, origem da imagem (classe e particao) e sementes

Para ilustrar, as oclusoes com probabilidade < 1 no treino (Random Erasing do DA3, do DA4 e do DA6) sao aplicadas
com probabilidade 1 nesta figura; o treino continua com 0,25. A imagem original e so lida, nunca alterada.

Uso (na pasta aircraft-comparison):
  .venv\\Scripts\\python.exe scripts\\plot_augmentacoes.py --imagem "C:\\...\\MilitaryUnified\\F22\\xxx.jpg"
  .venv\\Scripts\\python.exe scripts\\plot_augmentacoes.py --imagem <caminho> --amostras 4 --semente 0
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from aircmp.config import load_config  # noqa: E402
from aircmp.datasets import build_transforms, load_rgb  # noqa: E402
from aircmp.split import load_split, manifest_dir_for  # noqa: E402

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # normalizacao ImageNet (a dos quatro checkpoints)
INK, INK2 = "#0b0b0b", "#52514e"
DESC = {"DA1": "geométrica", "DA2": "fotométrica", "DA3": "Random Erasing\n(1 bloco)",
        "DA4": "Random Erasing\ndo timm (1–3 blocos)", "DA5": "GBGM"}
CAPTION_DESC = {"DA1": "geométrica (espelhamento horizontal, rotação de até ±10° e escala de 75% a 100% em posição "
                       "aleatória)",
                "DA2": "fotométrica (brilho, contraste e saturação ±20% e matiz ±0,02)",
                "DA3": "Random Erasing com um bloco",
                "DA4": "Random Erasing com 1 a 3 blocos",
                "DA5": "GBGM, oclusão das regiões mais homogêneas da foto"}
SPLIT_PT = {"train": "treino", "val": "validação", "test": "teste"}


def _seed(s: int) -> None:
    """O timm sorteia com o modulo random; o resto, com o torch (como nos workers do DataLoader)."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _illustrative(cfg: dict) -> dict:
    """So para a figura: oclusoes com probabilidade < 1 passam a 1 (o treino nao muda)."""
    a = cfg["augment"]
    if float(a.get("random_erasing") or 0) > 0:
        a["random_erasing"] = 1.0
    for key in ("random_erasing_timm", "gbgm"):
        if float((a.get(key) or {}).get("probability") or 0) > 0:
            a[key]["probability"] = 1.0
    return cfg


def _lista(itens: list[str]) -> str:
    """'A', 'A e B', 'A, B e C'."""
    return itens[0] if len(itens) == 1 else ", ".join(itens[:-1]) + " e " + itens[-1]


def _to_array(x: torch.Tensor) -> np.ndarray:
    m, s = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    return (x * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


def _origin(path: Path, cfg: dict) -> tuple[str, str]:
    """Classe e particao da imagem no holdout do protocolo ('' se ela nao estiver nele)."""
    target = str(path.resolve()).lower()
    for split, df in load_split(manifest_dir_for(cfg)).items():
        hit = df[df["path"].str.lower() == target]
        if len(hit):
            return str(hit.iloc[0]["label"]), split
    return path.parent.name, ""


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--imagem", required=True, help="caminho da imagem (somente leitura)")
    ap.add_argument("--amostras", type=int, default=4, help="sorteios por configuracao")
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--saida", default=str(PROJECT_ROOT / "outputs" / "figuras" / "augmentacoes"))
    ap.add_argument("--formatos", nargs="+", default=["png", "pdf"], choices=["png", "pdf", "svg"])
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    path = Path(args.imagem)
    if not path.is_file():
        raise SystemExit(f"Imagem nao encontrada: {path}")
    base = load_config()
    selected = list(base["protocol"].get("selected_augment_presets") or ["DA1", "DA3"])
    configs = [(f"DA{i}", [f"DA{i}"]) for i in range(1, 6)] + [("DA6", selected)]
    label, split = _origin(path, base)
    out = Path(args.saida) / f"{path.parent.name}_{path.stem}"
    (out / "individuais").mkdir(parents=True, exist_ok=True)

    photo = load_rgb(str(path), int(base["image_size"]))    # mesmo carregamento do treino
    ref = _to_array(build_transforms(base, MEAN, STD, train=False)(photo))   # DA0 = pipeline da avaliacao
    Image.fromarray((ref * 255).round().astype(np.uint8)).save(out / "individuais" / "DA0.png")
    rows = []
    for r, (name, presets) in enumerate(configs, start=1):
        cfg = _illustrative(load_config(overrides=[f"augment_presets=[{', '.join(presets)}]"]))
        tf = build_transforms(cfg, MEAN, STD, train=True)
        samples = []
        for k in range(1, args.amostras + 1):
            _seed(args.semente * 1000 + r * 10 + k)
            img = _to_array(tf(photo))
            samples.append(img)
            Image.fromarray((img * 255).round().astype(np.uint8)).save(out / "individuais" / f"{name}_{k}.png")
        desc = DESC.get(name) or " + ".join(presets)
        rows.append((f"{name}\n{desc}", samples))

    n_cols = args.amostras + 1
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(1.5 * n_cols, 1.5 * len(rows)), squeeze=False)
    for r, (row_label, samples) in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(ref if c == 0 else samples[c - 1], interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title("Sem aumento\n(DA0)" if c == 0 else f"Sorteio {c}", fontsize=9, color=INK2)
        axes[r, 0].set_ylabel(row_label, rotation=0, ha="right", va="center", fontsize=9, color=INK, labelpad=6)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    for fmt in args.formatos:
        fig.savefig(out / f"augmentacoes.{fmt}", dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    origem = f"conjunto de {SPLIT_PT[split]}" if split else "fora da partição do protocolo"
    items = "; ".join(f"{n}, {CAPTION_DESC[n]}" for n, _ in configs[:-1]) + f"; DA6, combinação de {_lista(selected)}"
    occ6 = [p for p in selected if p in ("DA3", "DA4")]    # oclusoes com p < 1 no treino que entram no DA6
    ocl = _lista(["DA3", "DA4"] + ([f"a parte de {_lista(occ6)} no DA6"] if occ6 else []))
    caption = (f"Exemplos das configurações de data augmentation da Fase 2 aplicadas a uma imagem da classe {label} "
               f"({origem}). A primeira coluna mostra a entrada sem aumento (DA0): a imagem redimensionada por "
               f"letterbox para 224 × 224 px, com preenchimento na cor média. As demais colunas mostram "
               f"{args.amostras} sorteios do pipeline de treino de cada configuração: {items}. Para ilustração, a "
               f"probabilidade das oclusões aleatórias ({ocl}) foi fixada em 1; no treino, ela é 0,25.")
    (out / "LEGENDA.txt").write_text(
        f"Sugestao de legenda:\n{caption}\n\nImagem: {path}\nClasse: {label} | particao: {split or '-'}\n"
        f"Sementes: {args.semente} (sorteio k da linha r usa semente*1000 + r*10 + k)\n"
        f"DA6 = {selected} (protocol.selected_augment_presets)\n", encoding="utf-8")
    print(f"Figura e imagens em {out}")


if __name__ == "__main__":
    main()
