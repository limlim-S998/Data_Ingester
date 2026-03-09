"""
This file contains the code to ingest a data file and store it in a specified location.
It is assumed that the file will be obtained via an API call or http request.

The main function will take the following parameters:
- url: The URL from which to download the data file.
- output_path: The path where the downloaded data file will be stored.
- chunk_size: The number of bytes to stream per chunk (default is 65,536 / 64KB).
- decompress: Whether to automatically decompress .zip / .gz / .tar.gz archives (default True).

Returns a dict with file metadata (name, path, size_bytes, content_type, extracted_files) for use
by downstream processing. extracted_files is a list of paths if an archive was decompressed, else [].

Example urls for testing:
https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data
https://github.com/lerocha/chinook-database/raw/master/ChinookDatabase/DataSources/Chinook_Sqlite.sqlite
"""

import gzip
import os
import shutil
import tarfile
import zipfile
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def _make_session(retries: int = 3, backoff_factor: float = 1.0) -> requests.Session:
    retry = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))
    return session


def _decompress(file_path: Path, extract_dir: Path) -> list[Path]:
    """Decompress an archive and return a list of extracted file paths."""
    name = file_path.name.lower()

    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        with tarfile.open(file_path, "r:gz") as tf:
            tf.extractall(extract_dir)
            return [extract_dir / m for m in tf.getnames()]

    if name.endswith(".tar"):
        with tarfile.open(file_path, "r:") as tf:
            tf.extractall(extract_dir)
            return [extract_dir / m for m in tf.getnames()]

    if name.endswith(".zip"):
        with zipfile.ZipFile(file_path, "r") as zf:
            zf.extractall(extract_dir)
            return [extract_dir / n for n in zf.namelist()]

    if name.endswith(".gz"):
        # Single-file gzip (e.g. data.csv.gz → data.csv)
        out_path = extract_dir / file_path.with_suffix("").name
        with gzip.open(file_path, "rb") as gz_in, open(out_path, "wb") as out:
            shutil.copyfileobj(gz_in, out)
        return [out_path]

    return []


def retrieve_file(
    url: str,
    output_directory: Path | str,
    chunk_size: int = 65536,
    decompress: bool = True,
) -> dict:
    """
    Retrieves a data file from a specified URL and stores it in the given output path.

    Writes in binary mode, which is correct for all file types (CSV, SQLite, Parquet,
    Excel, etc.). Optionally decompresses .zip, .gz, .tar.gz, and .tgz archives.
    Retries up to 3 times on transient 5xx errors with exponential backoff.

    Parameters:
    - url (str): The URL from which to download the data file.
    - output_directory (Path | str): The directory for the downloaded file.
    - chunk_size (int): Bytes per streamed chunk (default 65,536 / 64KB).
    - decompress (bool): Auto-decompress recognized archive formats (default True).

    Returns:
    - dict with keys: name, path, size_bytes, content_type, extracted_files
    """

    session = _make_session()
    response = session.get(url, stream=True)
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "unknown")

    # Ensure output directory exists or prompt to create it

    output_directory = Path(output_directory)

    output_path = output_directory / os.path.basename(url)

    if not output_path.parent.exists():
        confirmation = input("Output directory does not exist. Create it? (y/n): ")

        if confirmation.lower() == "y" or confirmation.lower() == "yes":
            output_path.parent.mkdir(parents=True, exist_ok=True)

        else:
            print("Aborting download.")
            return {"status": "aborted", "reason": "output directory does not exist"}

    with open(output_path, "wb") as file:
        for chunk in response.iter_content(chunk_size=chunk_size):
            file.write(chunk)

    file_size = output_path.stat().st_size
    file_name = output_path.name
    extract_dir = output_path.parent

    extracted_files = []
    if decompress:
        extracted_files = _decompress(output_path, extract_dir)
        if extracted_files:
            print(f"Decompressed {len(extracted_files)} file(s) to {extract_dir}")

    print(
        f"Downloaded '{file_name}' ({content_type}) — {file_size:,} bytes → {output_path}"
    )

    return {
        "name": file_name,
        "path": output_path,
        "size_bytes": file_size,
        "content_type": content_type,
        "extracted_files": extracted_files,
    }
