a) **ky\_permit\_scraper\_boundary\_permit\_erosional\_feature\_join.py** - bind erosional features to permit numbers



* Run in ArcPy console





b) **ky\_permit\_scraper\_pipeline\_v2.py** - Permit scraping; done on a region by region basis; merged later



&#x09;1) ky\_permit\_scraper\_format\_input\_csv.py raw\_csv.csv formatted\_csv.csv -o formatted\_csv.csv



&#x09;2) ky\_permit\_scraper\_csv\_loop\_w\_feature\_id.py formatted\_csv.csv --> raw\_html\_directory/permit\_X\_fid\_Y\_page.html



&#x09;3) ky\_permit\_scraper\_middle\_man\_cleaner\_directory.py raw\_html\_directory cleaned\_html\_directory



&#x09;4) ky\_permit\_scraper\_clean\_html2json\_directory.py cleaned\_html\_directory --> output\_json\_directory/permit\_X\_fid\_Y\_page.json



&#x09;5) ky\_permit\_scraper\_json\_combine.py output\_json\_directory -o combined.json

&#x20;

* Run from terminal





c) **ky\_permit\_scraper\_merge\_all.py** - merge regional jsons into master json

* Run from terminal

