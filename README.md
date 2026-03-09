# data-ingest

A lightweight pipeline for downloading files from URLs and summarising their contents in the terminal.

## Features

- **Retrieval** — downloads files over HTTP with retry logic and optional decompression (`.gz`, `.zip`, `.tar.gz`)
- **Ingestion** — reads files in chunks and computes summary statistics without loading the full dataset into memory
- **Supported formats** — CSV, JSON, Parquet, Excel (`.xls`/`.xlsx`), SQLite (`.sqlite`/`.db`)
- **Statistics reported** — row/column counts, missing values, data types, numeric mean/median/std, unique counts, category value counts, datetime min/max/span

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from src.retrieve_file import retrieve_file
from src.ingest_data import ingest_data

# Download a file
meta = retrieve_file("https://example.com/dataset.csv", output_directory="./data/")

# Summarise it
ingest_data(meta["path"])

# SQLite — specify a table
ingest_data("./data/chinook.sqlite", table_name="Invoice")

# CSV without a header row — supply column names
ingest_data("./data/iris.csv", headers=["sepal_length", "sepal_width", "petal_length", "petal_width", "class"])
```

## Project structure

```
data-ingest/
├── src/
│   ├── retrieve_file.py   # HTTP download with retry and decompression
│   └── ingest_data.py     # Chunked reader and stat descriptor pipeline
├── requirements.txt
└── data/                  # Downloaded files — gitignored
```
