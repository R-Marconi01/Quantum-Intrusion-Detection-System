"""Salvataggio di tabelle (CSV + LaTeX), figure e metadati JSON."""

import json
from pathlib import Path

import pandas as pd

from .config import RESULTS_DIR, FIGURES_DIR

__all__ = ["ensure_dir", "save_table", "save_json", "to_latex"]


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def to_latex(df: pd.DataFrame, caption: str = "", label: str = "",
             float_fmt: str = "%.2f") -> str:
    # caption/label richiedono jinja2 (pandas Styler); se manca, ripiega su una
    # tabella semplice e avvolge a mano in un ambiente table.
    try:
        return df.to_latex(index=False, caption=caption, label=label,
                           float_format=float_fmt, escape=False)
    except (TypeError, ImportError):
        body = df.to_latex(index=False, float_format=float_fmt)
        if not caption and not label:
            return body
        cap = f"\\caption{{{caption}}}\n" if caption else ""
        lab = f"\\label{{{label}}}\n" if label else ""
        return f"\\begin{{table}}[ht]\n\\centering\n{body}{cap}{lab}\\end{{table}}\n"


def save_table(df: pd.DataFrame, name: str, caption: str = "", label: str = "",
               results_dir=RESULTS_DIR):
    """Salva un DataFrame come CSV e come tabella LaTeX in results/."""
    ensure_dir(results_dir)
    csv_path = Path(results_dir) / f"{name}.csv"
    tex_path = Path(results_dir) / f"{name}.tex"
    df.to_csv(csv_path, index=False)
    with open(tex_path, "w") as f:
        f.write(to_latex(df, caption=caption, label=label))
    print(f"[salvato] {csv_path}")
    print(f"[salvato] {tex_path}")
    return csv_path


def save_json(obj: dict, name: str, results_dir=RESULTS_DIR):
    ensure_dir(results_dir)
    path = Path(results_dir) / f"{name}.json"
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    print(f"[salvato] {path}")
    return path


def figure_path(name: str) -> Path:
    ensure_dir(FIGURES_DIR)
    return Path(FIGURES_DIR) / name
