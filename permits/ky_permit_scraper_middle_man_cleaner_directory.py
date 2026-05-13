# -*- coding: utf-8 -*-
"""
Created on Wed Aug 13 09:41:32 2025

@author: miles
"""
from bs4 import BeautifulSoup
import argparse
import os

def extract_relevant_panel(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")

    # The key div holding the relevant data panels
    permit_panel = soup.find("div", id="SelectedPermitDetails")

    if permit_panel:
        clean_html = permit_panel.prettify()
        with open(output_file, "w", encoding="utf-8") as out:
            out.write(clean_html)
        print(f"Cleaned HTML saved to {output_file}")
    else:
        print(f"No relevant permit panel found in {input_file}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean permit HTML files in a directory.")
    parser.add_argument("input_dir", help="Path to directory containing HTML files")
    parser.add_argument("output_dir", help="Path to save cleaned HTML files")
    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        print(f"Input directory not found: {args.input_dir}")
    else:
        os.makedirs(args.output_dir, exist_ok=True)

        for filename in os.listdir(args.input_dir):
            if filename.lower().endswith(".html"):
                input_path = os.path.join(args.input_dir, filename)
                output_path = os.path.join(args.output_dir, filename)
                extract_relevant_panel(input_path, output_path)
