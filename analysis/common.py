"""Dataset retrieval with pinned SHA-256 checksums. Data files are not committed."""
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW = "https://raw.githubusercontent.com/"

SOURCES = {
    "boston": (RAW + "vincentarelbundock/Rdatasets/master/csv/MASS/Boston.csv",
               "654ae93c04416defb2b3752951a7f4357d5951c84c02371b80b48a4492337f86"),
    "airquality": (RAW + "vincentarelbundock/Rdatasets/master/csv/datasets/airquality.csv",
                   "65d2c4afd976c169af9bb0bd97e9e78e1e8a185f1b52e2e3153e30f90c7fb5f8"),
    "titanic": (RAW + "mwaskom/seaborn-data/master/titanic.csv",
                "81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2"),
    "penguins": (RAW + "mwaskom/seaborn-data/master/penguins.csv",
                 "e07636bd8af74260099ea2f8678e2eabbf35def579940cc76f67061ee16c06c1"),
    "diamonds": (RAW + "mwaskom/seaborn-data/master/diamonds.csv",
                 "9574730b03aba241d899c4a97511c5061b19358fab89510774fb6c24168345c4"),
    "wine_red": (RAW + "shrikant-temburwar/Wine-Quality-Dataset/master/winequality-red.csv",
                 "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e"),
    "wine_white": (RAW + "shrikant-temburwar/Wine-Quality-Dataset/master/winequality-white.csv",
                   "76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836"),
}


def fetch(name):
    """Return the local path of a dataset, downloading it once and verifying its checksum."""
    url, digest = SOURCES[name]
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:  # public GitHub raw URL
            path.write_bytes(r.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {name}: delete {path} and re-fetch, "
                         "or update the pinned hash after reviewing the new file")
    return path


def available(*names):
    return all((DATA_DIR / f"{n}.csv").exists() for n in names)


def load(name):
    p = fetch(name)
    if name.startswith("wine_"):
        return pd.read_csv(p, sep=";")
    df = pd.read_csv(p)
    return df.drop(columns=["rownames"]) if "rownames" in df.columns else df


def load_wine():
    red, white = load("wine_red"), load("wine_white")
    red["type"], white["type"] = "red", "white"
    df = pd.concat([red, white], ignore_index=True)
    df.columns = [c.replace(" ", "_") for c in df.columns]
    return df
