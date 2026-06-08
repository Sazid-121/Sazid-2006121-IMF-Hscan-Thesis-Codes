import os
import numpy as np
import pandas as pd
import scipy.io


DATA_PATH = r"D:\Thesis\DSP-LAB\OASBUD dataset\OASBUD.mat"

# Where to save the CSV
OUT_CSV = os.path.join(os.path.dirname(DATA_PATH), "oasbud_case_rf_class.csv")

# If you want text labels for filenames (adjust if your mapping is different)
CLASS_MAP = {
    0: "benign",
    1: "malignant",
}


def _to_scalar(x):
    """Convert MATLAB-loaded values into a clean Python scalar/string."""
    if x is None:
        return None

    # Unwrap numpy arrays of size 1
    if isinstance(x, np.ndarray):
        if x.size == 0:
            return None
        if x.size == 1:
            return _to_scalar(x.item())
        # If it's a char array or string array, join it
        if x.dtype.kind in ("U", "S"):
            return "".join(x.astype(str).ravel().tolist())
        return x  # leave other arrays as-is

    # MATLAB char sometimes comes as bytes
    if isinstance(x, (bytes, bytearray)):
        try:
            return x.decode("utf-8", errors="ignore")
        except Exception:
            return str(x)

    return x


def load_oasbud_data(mat_path: str):
    S = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    if "data" not in S:
        raise KeyError("Could not find key 'data' in MAT file. Check OASBUD .mat structure.")
    return S["data"]


def make_case_rf_class_csv(data_path: str, out_csv: str):
    data = load_oasbud_data(data_path)

    rows = []
    for i, case_obj in enumerate(data):
        case_num = i + 1  # 1..100
        case_id = f"case{case_num:03d}"

        # Read fields from the struct
        _id = _to_scalar(getattr(case_obj, "id", None))
        birads = _to_scalar(getattr(case_obj, "birads", None))
        cls = _to_scalar(getattr(case_obj, "class", None))

        # class should be numeric 0/1 in your screenshot; force int when possible
        try:
            cls_int = int(cls)
        except Exception:
            cls_int = cls  # keep as-is if something unexpected

        cls_label = CLASS_MAP.get(cls_int, str(cls_int))

        # Duplicate rows for rf1 and rf2 (same class)
        for rf_field, rf_num in (("rf1", 1), ("rf2", 2)):
            rows.append(
                {
                    "case": case_num,          # 1..100
                    "case_id": case_id,        # case001..case100
                    "rf_field": rf_field,      # rf1 / rf2
                    "rf_num": rf_num,          # 1 / 2
                    "class": cls_int,          # 0/1
                    "class_label": cls_label,  # benign/malignant (from CLASS_MAP)
                    "birads": birads,          # optional but useful
                    "id": _id,                 # optional
                }
            )

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)

    print(f"Saved CSV: {out_csv}")
    print(f"Rows: {len(df)} (expected {len(data) * 2})")
    print(df.head(6).to_string(index=False))


if __name__ == "__main__":
    make_case_rf_class_csv(DATA_PATH, OUT_CSV)
