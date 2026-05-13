# -*- coding: utf-8 -*-
"""
Updated to include FID in output filenames
"""

import csv
import time
import random
import argparse
import os
import glob
import shutil
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.action_chains import ActionChains

# Argument parsing
parser = argparse.ArgumentParser()
parser.add_argument("csvfile", nargs="?", help="Input CSV file with permit numbers and FIDs")
args = parser.parse_args()

# Input CSV fallback
if args.csvfile and os.path.exists(args.csvfile):
    input_csv = args.csvfile
else:
    input_csv = input("Enter path to input CSV file: ").strip()
    if not os.path.exists(input_csv):
        print("File not found. Exiting.")
        exit(1)

# Start browser
driver = webdriver.Chrome()

# Loop through CSV
with open(input_csv, newline='') as csvfile:
    reader = csv.DictReader(csvfile)
    for row in reader:
        permit_number = row['permit_number']
        fid = row.get('FID', 'unknown')  # fallback if 'fid' is missing
        # --- SKIP permits with unknown or wildcard numbers ---
        p_norm = (permit_number or '').strip().upper()
        if (not p_norm) or p_norm == 'UNKNOWN' or 'X' in p_norm:
            print(f"Skipping ambiguous permit '{permit_number}' (FID: {fid})")
            continue
# --- SKIP RE-DOWNLOAD & MATERIALIZE PER-FID FILE FROM CACHE ---
        target = f"permit_{permit_number}_fid_{fid}_page.html"
        if os.path.exists(target):
            print(f"Already have {target}; skipping download.")
            continue

        matches = glob.glob(f"permit_{permit_number}_fid_*_page.html")
        if matches:
            src = matches[0]
            if src != target:
                shutil.copy2(src, target)
                print(f"Reused cached {os.path.basename(src)} → {os.path.basename(target)} (no download).")
            else:
                print(f"Already have {target}; skipping download.")
            continue
        # --- proceed to site interaction only if nothing cached ---
        url = f"http://smis.ky.gov/SMIS.Web/Permits?q={permit_number}"

        print(f"Processing permit {permit_number} (FID: {fid})...")
        driver.get(url)
        time.sleep(random.uniform(4, 7))  # random delay

        
        try:
            permit_link = driver.find_element(By.XPATH, "//tr[contains(@class, 'k-master-row')]")
            actions = ActionChains(driver)
            actions.move_to_element(permit_link).click().perform()
            time.sleep(random.uniform(4, 7))
            print(f"Clicked on permit {permit_number} link.")
        except Exception as e:
            print(f"Error clicking permit {permit_number} link:", e)
            continue

        # New output filename with FID embedded
        output_filename = f"permit_{permit_number}_fid_{fid}_page.html"
        with open(output_filename, "w", encoding="utf-8") as file:
            file.write(driver.page_source)
        print(f"Saved to {output_filename}")
        time.sleep(random.uniform(2, 4))

# Done
driver.quit()
