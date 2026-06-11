"""Download the IBM Telco Customer Churn dataset into data/telco_churn.csv."""
import urllib.request
from pathlib import Path

URL = ("https://raw.githubusercontent.com/treselle-systems/"
       "customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv")
DEST = Path(__file__).resolve().parent.parent / "data" / "telco_churn.csv"

def main():
    DEST.parent.mkdir(exist_ok=True)
    print(f"Downloading dataset -> {DEST}")
    urllib.request.urlretrieve(URL, DEST)
    print("Done.")

if __name__ == "__main__":
    main()
