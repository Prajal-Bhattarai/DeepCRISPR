"""Raw data ingestion. Excel sheets are treated as cell lines unless a
cell-line column is given."""
from pathlib import Path

import pandas as pd


def load_raw(path: str | Path, seq_col: str, label_col: str,
             cell_line_col: str | None = None) -> pd.DataFrame:
    """Return a DataFrame with columns: sequence, label, cell_line (+ originals).

    - .xlsx/.xls: every sheet is read; the sheet name becomes `cell_line`
      unless `cell_line_col` exists in the sheet.
    - .csv: read as a single table; cell_line is 'all' unless `cell_line_col` is given.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Put the dataset there (see data/README.md).")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None)
    elif path.suffix.lower() == ".csv":
        sheets = {"all": pd.read_csv(path)}
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    frames = []
    for name, df in sheets.items():
        if seq_col not in df.columns or label_col not in df.columns:
            print(f"[loader] skipping sheet '{name}': columns {list(df.columns)}")
            continue
        df = df.copy()
        df["cell_line"] = df[cell_line_col].astype(str) if (
            cell_line_col and cell_line_col in df.columns) else str(name)
        frames.append(df)
    if not frames:
        raise ValueError(f"No sheet contains columns '{seq_col}' and '{label_col}'.")

    out = pd.concat(frames, ignore_index=True)
    out = out.rename(columns={seq_col: "sequence", label_col: "label"})
    return out
