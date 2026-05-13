#!/usr/bin/env python3
"""
convert_drainage_area_ft2_to_m2.py

Converts all specific drainage-area summary columns (med*, mean*, max*) from feet (ft2/ft)
to meters (m2/m) in your master CSV. Writes <input>_m.csv by default.

Example:
  python convert_drainage_area_ft_to_m.py -i master_Drainage_area_fd8.csv
  # => writes master_Drainage_area_fd8_m.csv

If you prefer to rename the converted columns (e.g., med10_1_m2), pass --rename-cols.
If you want to overwrite the same file, pass --inplace (a .bak is created).
"""

import argparse, sys, re
from pathlib import Path
import pandas as pd
import numpy as np

FT_TO_M = 0.3048

PAT = re.compile(r'^\s*(med|mean|max)\s*\d+\s*_(?:1|2|3)\s*$', re.IGNORECASE)
# Example matches: med10_1, mean25_2, max20_3 (case-insensitive, extra spaces tolerated)

def pick_columns(df):
    cols = []
    for c in df.columns:
        name = str(c)
        if PAT.match(name):
            cols.append(c)
    return cols

def main():
    ap = argparse.ArgumentParser(description="Convert med*/mean*/max* drainage-area columns ft→m.")
    ap.add_argument("-i", "--in", dest="in_csv", required=True, help="Input CSV (specific drainage area, in ft).")
    ap.add_argument("-o", "--out", dest="out_csv", help="Output CSV (default: <input>_m.csv).")
    ap.add_argument("--rename-cols", action="store_true",
                    help="Append _m to each converted column name (default: keep original names).")
    ap.add_argument("--inplace", action="store_true",
                    help="Overwrite input file (creates <input>.bak first).")
    args = ap.parse_args()

    in_path = Path(args.in_csv)
    if not in_path.exists():
        sys.exit(f"Input not found: {in_path}")

    try:
        df = pd.read_csv(in_path)
    except Exception as e:
        sys.exit(f"Failed to read CSV: {e}")

    cols = pick_columns(df)
    if not cols:
        sys.exit("No med*/mean*/max* columns matching pattern were found (e.g., med10_1, mean25_2, max20_3).")

    # Convert
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce") * FT_TO_M

    # Optionally rename converted columns
    if args.rename_cols:
        rename_map = {c: f"{c}_m" for c in cols}
        df = df.rename(columns=rename_map)

    # Decide output path
    if args.inplace:
        bak = in_path.with_suffix(in_path.suffix + ".bak")
        try:
            in_path.replace(bak)  # move original → .bak
        except Exception as e:
            sys.exit(f"Could not create backup {bak}: {e}")
        out_path = in_path  # write to original name
    else:
        if args.out_csv:
            out_path = Path(args.out_csv)
        else:
            out_path = in_path.with_name(in_path.stem + "_m" + in_path.suffix)

    try:
        df.to_csv(out_path, index=False)
    except Exception as e:
        sys.exit(f"Failed to write CSV: {e}")

    print(f"Converted {len(cols)} column(s) from ft²→m² and wrote: {out_path}")
    print("Columns converted:")
    for c in cols:
        print("  -", c if not args.rename_cols else f"{c} → {c}_m")

if __name__ == "__main__":
    main()
