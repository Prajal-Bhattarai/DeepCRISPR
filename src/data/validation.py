"""Dataset validation. Reports problems; does not modify data."""
from dataclasses import dataclass, field, asdict

import pandas as pd

VALID_BASES = set("ACGT")


@dataclass
class ValidationReport:
    n_rows: int
    n_unique_seqs: int
    n_missing_seq: int
    n_missing_label: int
    n_invalid_chars: int
    length_counts: dict
    n_duplicate_rows: int
    n_seqs_with_conflicting_labels: int
    label_stats: dict
    issues: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["length_counts"] = {str(k): v for k, v in d["length_counts"].items()}
        return d

    def __str__(self) -> str:
        lines = [f"{k}: {v}" for k, v in self.__dict__.items() if k != "issues"]
        lines.append("ISSUES: " + ("none" if not self.issues else "; ".join(self.issues)))
        return "\n".join(lines)


def normalize_sequence(seq: str) -> str:
    """Uppercase, strip whitespace, convert RNA U to DNA T."""
    return seq.strip().upper().replace("U", "T")


def validate_dataset(df: pd.DataFrame, seq_col: str, label_col: str,
                     expected_len: int | None = None) -> ValidationReport:
    issues = []
    n_missing_seq = int(df[seq_col].isna().sum())
    n_missing_label = int(df[label_col].isna().sum())

    clean = df[seq_col].dropna().astype(str).map(normalize_sequence)
    n_invalid = int(clean.map(lambda s: not set(s) <= VALID_BASES).sum())
    length_counts = clean.str.len().value_counts().to_dict()
    if expected_len is not None and set(length_counts) != {expected_len}:
        issues.append(f"lengths differ from expected {expected_len}: {length_counts}")

    tmp = df[[seq_col, label_col]].dropna().copy()
    tmp[seq_col] = tmp[seq_col].astype(str).map(normalize_sequence)
    n_dup_rows = int(tmp.duplicated().sum())
    n_conflict = int((tmp.groupby(seq_col)[label_col].nunique() > 1).sum())

    if n_missing_seq or n_missing_label:
        issues.append("missing values present")
    if n_invalid:
        issues.append(f"{n_invalid} sequences contain non-ACGT characters")
    if n_dup_rows:
        issues.append(f"{n_dup_rows} exact duplicate rows")
    if n_conflict:
        issues.append(f"{n_conflict} sequences appear with different labels "
                      "(expected if the same sgRNA was measured in several cell lines)")

    return ValidationReport(
        n_rows=len(df),
        n_unique_seqs=int(clean.nunique()),
        n_missing_seq=n_missing_seq,
        n_missing_label=n_missing_label,
        n_invalid_chars=n_invalid,
        length_counts=length_counts,
        n_duplicate_rows=n_dup_rows,
        n_seqs_with_conflicting_labels=n_conflict,
        label_stats={k: float(v) for k, v in df[label_col].describe().round(4).items()},
        issues=issues,
    )
