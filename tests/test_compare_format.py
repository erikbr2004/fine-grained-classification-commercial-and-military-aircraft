"""Tabelas Markdown das comparacoes: learning rates pequenos nao podem virar 0.0000."""
import pandas as pd

from aircmp.compare import md_table


def test_markdown_keeps_small_learning_rates_readable():
    t = md_table(pd.DataFrame({"lr": [3e-05, 1e-03], "F1 macro": [0.81234, 0.8], "LR na parada (% max)": [2.0, None]}))
    assert "3e-05" in t and "0.001" in t and "0.0000" not in t
    assert "| 3e-05 | 0.8123 | 2.0 |" in t and "| 0.001 | 0.8000 | n/a |" in t
    assert "| 2.5 |" in md_table(pd.DataFrame({"LR na parada (% max)": ["2.5"]}))   # texto ja formatado
