# -*- coding: utf-8 -*-
"""
Created on Wed Aug 13 13:53:06 2025

@author: lil milesy
"""
# -*- coding: utf-8 -*-
"""
Pipeline runner (v2) — fixes Step 4 so JSONs are moved from cleaned_html -> json.
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path
from datetime import datetime
import shutil
import glob
import time

start_time = time.time()

def run_step(cmd, cwd, log_path):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["UTF8"] = "1"

    cwd = str(cwd)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"[{datetime.now().isoformat()}] CWD: {cwd}\n")
        log.write(f"[{datetime.now().isoformat()}] CMD: {' '.join(map(str, cmd))}\n\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed (see log): {log_path}")

def process_one(csv_path: Path, code_dir: Path, permits_dir: Path, overwrite: bool):
    csv_path = csv_path.resolve()
    job_name = csv_path.stem  # e.g., 'jamboree'
    job_dir = (permits_dir / job_name).resolve()
    dirs = {
        "job": job_dir,
        "formatted": job_dir / "formatted",
        "raw_html": job_dir / "raw_html",
        "cleaned_html": job_dir / "cleaned_html",
        "json": job_dir / "json",
        "logs": job_dir / "logs",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    formatted_csv = dirs["formatted"] / f"{job_name}_formatted.csv"
    combined_json = job_dir / f"{job_name}_combined.json"
    # ndjson = job_dir / f"{job_name}.ndjson"  # optional

    # --- Step 1: format input ---
    # ky_permit_scraper_format_input_csv.py <raw_csv.csv> -o <formatted_csv.csv>
    if overwrite or not formatted_csv.exists():
        run_step(
            [sys.executable, str(code_dir / "ky_permit_scraper_format_input_csv.py"),
             str(csv_path), "-o", str(formatted_csv)],
            cwd=dirs["job"],
            log_path=dirs["logs"] / "1_format_input.log"
        )

    # --- Step 2: scrape raw HTML ---
    # ky_permit_scraper_csv_loop_w_feature_id.py <formatted_csv.csv>
    # Scraper writes into CWD, so set CWD to raw_html.
    if overwrite or not any(dirs["raw_html"].glob("*.html")):
        run_step(
            [sys.executable, str(code_dir / "ky_permit_scraper_csv_loop_w_feature_id.py"),
             str(formatted_csv)],
            cwd=dirs["raw_html"],
            log_path=dirs["logs"] / "2_scrape_raw_html.log"
        )

    # --- Step 3: extract relevant panel from HTML ---
    # ky_permit_scraper_middle_man_cleaner_directory.py <raw_html> <cleaned_html>
    if overwrite or not any(dirs["cleaned_html"].glob("*.html")):
        run_step(
            [sys.executable, str(code_dir / "ky_permit_scraper_middle_man_cleaner_directory.py"),
             str(dirs["raw_html"]), str(dirs["cleaned_html"])],
            cwd=dirs["job"],
            log_path=dirs["logs"] / "3_clean_html.log"
        )

    # --- Step 4: convert cleaned HTML -> JSON files ---
    # NOTE: Your converter only takes input_dir and writes JSONs into that same dir.
    #       Run it against cleaned_html, then MOVE *.json into json/ so Step 5 can find them.
    run_converter = overwrite or not any(dirs["json"].glob("*.json"))
    if run_converter:
        # 4a) Run converter on cleaned_html (no output-dir arg supported)
        run_step(
            [sys.executable, str(code_dir / "ky_permit_scraper_clean_html2json_directory.py"),
             str(dirs["cleaned_html"])],
            cwd=dirs["job"],  # cwd irrelevant; we pass absolute input dir
            log_path=dirs["logs"] / "4_html_to_json.log"
        )

        # 4b) Move any JSONs produced in cleaned_html to json
        src_jsons = list(dirs["cleaned_html"].glob("*.json"))
        for src in src_jsons:
            dst = dirs["json"] / src.name
            if dst.exists():
                if overwrite:
                    dst.unlink()
                else:
                    # keep existing; skip move
                    continue
            shutil.move(str(src), str(dst))

        # Sanity check
        if not any(dirs["json"].glob("*.json")):
            raise RuntimeError(
                f"No JSON files were created in {dirs['json']}. "
                f"Check {dirs['logs'] / '4_html_to_json.log'} and confirm "
                f"the converter produced .json files into {dirs['cleaned_html']}."
            )

    # --- Step 5: combine JSONs (organized by FID) ---
    # ky_permit_scraper_json_combine.py <json_dir> -o <combined.json> [--out-ndjson ...]
    if overwrite or not combined_json.exists():
        cmd = [sys.executable, str(code_dir / "ky_permit_scraper_json_combine.py"),
               str(dirs["json"]), "-o", str(combined_json)]
        # If you want NDJSON too:
        # cmd += ["--out-ndjson", str(ndjson)]
        run_step(cmd, cwd=dirs["job"], log_path=dirs["logs"] / "5_combine_json.log")

    print(f"Done: {job_name}")
    print(f"  Job folder: {job_dir}")
    print(f"  Combined DB: {combined_json}")


def main():
    ap = argparse.ArgumentParser(description="Run the permit scraping pipeline for one or many CSVs (v2).")
    ap.add_argument("--code-dir", required=True, help="Folder containing your Python step scripts")
    ap.add_argument("--permits-dir", required=True, help="Parent folder where raw CSVs live and job outputs go")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--csv", help="Specific CSV filename in permits-dir (e.g., jamboree.csv)")
    g.add_argument("--all", action="store_true", help="Process all *.csv files found in permits-dir root")
    ap.add_argument("--overwrite", action="store_true", help="Redo steps even if outputs exist")
    args = ap.parse_args()

    code_dir = Path(args.code_dir).resolve()
    permits_dir = Path(args.permits_dir).resolve()
    if not code_dir.is_dir():
        sys.exit(f"Code directory not found: {code_dir}")
    if not permits_dir.is_dir():
        sys.exit(f"Permits directory not found: {permits_dir}")

    if args.csv:
        csv_path = permits_dir / args.csv
        if not csv_path.exists():
            sys.exit(f"CSV not found: {csv_path}")
        process_one(csv_path, code_dir, permits_dir, args.overwrite)
    else:
        csvs = sorted(permits_dir.glob("*.csv"))
        if not csvs:
            sys.exit(f"No CSVs in {permits_dir}")
        for csv_path in csvs:
            process_one(csv_path, code_dir, permits_dir, args.overwrite)

if __name__ == "__main__":
    main()

elapsed_time = time.time() - start_time
print(f"Total elapsed time: {elapsed_time:.2f} seconds")
