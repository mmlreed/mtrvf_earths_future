# -*- coding: utf-8 -*-
"""
Created on Wed Aug 13 10:19:53 2025

@author: miles
"""
# combine_permit_jsons_by_fid.py
import argparse, json, os, re, sys, glob
from collections import defaultdict

FILENAME_RE = re.compile(r'^permit_(.+?)_fid_(\d+)_page\.json$', re.IGNORECASE)

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def main(in_dir, out_json, out_ndjson=None):
    if not os.path.isdir(in_dir):
        print(f"Input directory not found: {in_dir}", file=sys.stderr)
        sys.exit(1)

    # DB structure: { FID (str) : { "fid": int, "permits": { permit_number (str): payload_dict } } }
    db = defaultdict(lambda: {"fid": None, "permits": {}})

    paths = glob.glob(os.path.join(in_dir, "*.json"))
    if not paths:
        print("No .json files found.", file=sys.stderr)
        sys.exit(2)

    for path in paths:
        fname = os.path.basename(path)
        m = FILENAME_RE.match(fname)
        if not m:
            # Skip files that don't match the expected pattern
            continue
        permit_num, fid = m.group(1), m.group(2)

        try:
            payload = load_json(path)
        except Exception as e:
            print(f"Failed to parse {fname}: {e}", file=sys.stderr)
            continue

        # Ensure DB record exists
        if db[fid]["fid"] is None:
            db[fid]["fid"] = int(fid)

        # De-dup behavior: keep first seen; change to 'overwrite=True' if you prefer last-write-wins
        if permit_num not in db[fid]["permits"]:
            # Store payload and also normalize a couple of identifiers for convenience
            item = dict(payload) if isinstance(payload, dict) else {"raw": payload}
            item.setdefault("Permit Number", permit_num)  # ensure present even if missing inside
            item.setdefault("_FID_from_filename", int(fid))
            db[fid]["permits"][permit_num] = item

    # Convert defaultdict to plain dict for output
    out_obj = {fid: {"fid": rec["fid"], "permits": rec["permits"]}
               for fid, rec in db.items()}

    # Write combined JSON database
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)
    print(f"Combined DB written to {out_json} ({len(out_obj)} FIDs)")

    # Optional: emit NDJSON (one line per (FID, permit))
    if out_ndjson:
        with open(out_ndjson, "w", encoding="utf-8") as f:
            for fid, rec in out_obj.items():
                for permit_num, payload in rec["permits"].items():
                    row = {
                        "fid": rec["fid"],
                        "permit_number": permit_num,
                        **payload
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"NDJSON written to {out_ndjson}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Combine scraped permit JSONs into a FID-organized database.")
    p.add_argument("input_dir", help="Directory containing permit_XXXX_fid_YYY_page.json files")
    p.add_argument("-o", "--out-json", default="combined_permits_by_fid.json",
                   help="Output combined JSON file (default: combined_permits_by_fid.json)")
    p.add_argument("--out-ndjson", default=None,
                   help="Optional NDJSON output (one record per (FID, permit))")
    args = p.parse_args()
    main(args.input_dir, args.out_json, args.out_ndjson)
