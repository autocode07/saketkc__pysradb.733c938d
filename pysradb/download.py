"""Utility function to download data"""

import hashlib
import math
import os
import numpy as np
import shutil
import requests
import requests_ftp
import sys
import warnings

from tqdm.autonotebook import tqdm

from .utils import requests_3_retries

requests_ftp.monkeypatch_session()
warnings.simplefilter(action="ignore", category=FutureWarning)


tqdm.pandas()


def millify(n):
    """Convert integer to human readable format.

    Parameters
    ----------
    n : int

    Returns
    -------
    millidx : str
              Formatted integer
    """
    millnames = ["", " KB", " MB", " GB", " TB"]
    # Source: http://stackoverflow.com/a/3155023/756986
    n = float(n)
    millidx = max(
        0,
        min(
            len(millnames) - 1, int(math.floor(0 if n == 0 else math.log10(abs(n)) / 3))
        ),
    )

    return "{:.1f}{}".format(n / 10 ** (3 * millidx), millnames[millidx])


def get_file_size(row, url_col):
    """Get size of file to be downloaded.

    Parameters
    ----------
    row: pd.DataFrame row

    url_col: str
        url_column

    Returns
    -------
    content_length: int
    """
    if row[url_col] is not None:
        url = row[url_col]
    else:
        url = row.download_url
    if url.startswith("ftp."):
        url = "ftp://" + url
    try:
        r = requests_3_retries().head(url)
        size = int(r.headers["content-length"])
        r.raise_for_status()
    except requests.exceptions.Timeout:
        sys.exit(f"Connection to {url} has timed out. Please retry.")
    except requests.exceptions.HTTPError:
        print(
            f"The download URL:  {url}  is likely invalid.\n"
            f"Removing {row.run_accession} from the download list\n",
            flush=True,
        )
        return np.NaN
    except KeyError:
        print("Key error for: " + url, flush=True)
        return 0
    return size


def md5_validate_file(file_path, md5_hash):
    """Check file containt against an MD5.

    Parameters
    ----------
    file_path: string
               Path to file
    md5_hash: string
             Expected md5 hash

    Returns
    -------
    valid: bool
           True if expected and observed md5 match
    """
    observed_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        while True:
            # read 1MB
            chunk = f.read(1000 * 1000)
            if not chunk:
                break
            observed_md5.update(chunk)
    return observed_md5.hexdigest() == md5_hash


def download_file(url, file_path, md5_hash=None, timeout=10, block_size=
    1024 * 1024, show_progress=False):
    """Resumable download.
    Expect the server to support byte ranges.

    Parameters
    ----------
    url: string
         URL
    file_path: string
               Local file path to store the downloaded file
    md5_hash: string
              Expected MD5 string of downloaded file
    timeout: int
             Seconds to wait before terminating request
    block_size: int
                Chunkx of bytes to read (default: 1024 * 1024 = 1MB)
    show_progress: bool
                   Show progress bar
    """
    # Handle FTP URLs
    if url.startswith("ftp."):
        url = "ftp://" + url
    
    # Check if file already exists for resumable download
    resume_header = {}
    initial_pos = 0
    if os.path.exists(file_path):
        initial_pos = os.path.getsize(file_path)
        resume_header['Range'] = f'bytes={initial_pos}-'
    
    try:
        # Make request with resumable headers
        response = requests_3_retries().get(url, headers=resume_header, stream=True, timeout=timeout)
        response.raise_for_status()
        
        # Get total file size
        if 'content-range' in response.headers:
            total_size = int(response.headers['content-range'].split('/')[-1])
        elif 'content-length' in response.headers:
            total_size = int(response.headers['content-length']) + initial_pos
        else:
            total_size = None
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        # Open file in append mode if resuming, otherwise write mode
        mode = 'ab' if initial_pos > 0 else 'wb'
        
        with open(file_path, mode) as f:
            # Initialize progress bar if requested
            if show_progress and total_size:
                pbar = tqdm(total=total_size, initial=initial_pos, unit='B', unit_scale=True, desc=os.path.basename(file_path))
            
            # Download in chunks
            for chunk in response.iter_content(chunk_size=block_size):
                if chunk:  # filter out keep-alive chunks
                    f.write(chunk)
                    if show_progress and total_size:
                        pbar.update(len(chunk))
            
            if show_progress and total_size:
                pbar.close()
    
    except requests.exceptions.RequestException as e:
        print(f"Error downloading {url}: {e}")
        # Remove partial file if download failed
        if os.path.exists(file_path):
            os.remove(file_path)
        raise
    
    # Validate MD5 hash if provided
    if md5_hash and os.path.exists(file_path):
        if not md5_validate_file(file_path, md5_hash):
            os.remove(file_path)
            raise ValueError(f"MD5 hash validation failed for {file_path}")
