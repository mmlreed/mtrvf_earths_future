# -*- coding: utf-8 -*-
"""
Created on Fri Aug  8 11:21:28 2025

@author: miles
"""
import re
import json
import argparse
import os
from bs4 import BeautifulSoup


def get_clean_text(tag):
    return tag.get_text(strip=True).replace('\xa0', ' ') if tag else None

def parse_html_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")

    data = {}

    data["Permit Number"] = get_clean_text(soup.select_one("label#lblPermitNumber a"))
    data["Issue Date"] = get_clean_text(soup.select_one("label#lblOrigIssueDate"))
    data["Mine Status"] = get_clean_text(soup.select_one("label#lblMineStatus"))
    data["Mine Name"] = get_clean_text(soup.select_one("label#lblMineName"))
    data["Primary Mine Type"] = get_clean_text(soup.select_one("label#lblPrimaryMineType"))
    data["Current Permitted Acres"] = get_clean_text(soup.select_one("label#lblCurrPermitAcres"))
    data["County"] = get_clean_text(soup.select_one("label#lblCountyDescription"))
    data["Quad"] = get_clean_text(soup.select_one("label#lblQuadDescription"))
    data["Region"] = get_clean_text(soup.select_one("label#lblRegionDescription"))
    data["Watershed"] = get_clean_text(soup.select_one("label#lblWatershedDescription"))
    data["Nearest Stream"] = get_clean_text(soup.select_one("label#lblNearestStream"))
    data["Underground Works"] = get_clean_text(soup.select_one("label#lblUndergroundWorks"))
    data["Acid Overburden"] = get_clean_text(soup.select_one("label#lblAcidOverburden"))

    # Transfer History
    data["Transfer History"] = []
    transfer_rows = soup.select("table#TransferHistoryTbl tr")[1:]
    for row in transfer_rows:
        cells = row.find_all("td")
        if len(cells) == 5:
            data["Transfer History"].append({
                "Permit From": get_clean_text(cells[0]),
                "Permit To": get_clean_text(cells[1]),
                "Unused": get_clean_text(cells[2]),
                "Date": get_clean_text(cells[3]),
                "Company": get_clean_text(cells[4])
            })

    # Coal Seams
    data["Coal Seams"] = []
    coal_rows = soup.select("table#CoalSeamsTbl tr")[1:]
    for row in coal_rows:
        cells = row.find_all("td")
        if len(cells) == 6:
            data["Coal Seams"].append({
                "Name": get_clean_text(cells[0]),
                "Acres": get_clean_text(cells[1]),
                "Thickness": get_clean_text(cells[2]),
                "Sulfur %": get_clean_text(cells[3]),
                "MSHA#": get_clean_text(cells[4]),
                "State File#": get_clean_text(cells[5]),
            })

    return data

def main():
    parser = argparse.ArgumentParser(description="Batch extract fields from HTML files in a directory.")
    parser.add_argument("input_dir", help="Directory containing HTML files")
    args = parser.parse_args()

    input_dir = args.input_dir
    html_files = [f for f in os.listdir(input_dir) if f.endswith(".html")]

    for filename in html_files:
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(input_dir, os.path.splitext(filename)[0] + ".json")

        try:
            data = parse_html_file(input_path)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"Processed: {filename}")
        except Exception as e:
            print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    main()
