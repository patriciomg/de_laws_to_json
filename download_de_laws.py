import os
import time
import zipfile
import xml.etree.ElementTree as ET
import re
import multiprocessing
from tqdm import tqdm
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

"""
This function downloads all (>6000) federal laws
from https://www.gesetze-im-internet.de/gii-toc.xml as
individual XML and copies them to ./de_federal_raw.

It does so using multiprocessing to speed up the process.
To use this in a Jupyter notebook you likely need to remove multiprocessing.

Prerequisites:
1) Create a virtual environment:
python3 -m venv ./.venv
source ./.venv/bin/activate

2) Install dependencies:
pip3 install tqdm requests

3) Run this script:
python3 download_de_laws.py
"""


# Number of parallel worker processes. The server resets connections when hit
# too hard, so keep this modest rather than using every core.
NUM_WORKERS = 4

# Per-process session, created lazily so each worker reuses one connection pool
# with built-in retries for transient network errors.
_session = None


def get_session():
    """Return a requests.Session with automatic retries for this process."""
    global _session
    if _session is None:
        _session = requests.Session()
        retry = Retry(
            total=5,
            connect=5,
            read=5,
            backoff_factor=1,  # waits 0s, 1s, 2s, 4s, 8s between retries
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(['GET']),
        )
        adapter = HTTPAdapter(max_retries=retry)
        _session.mount('https://', adapter)
        _session.mount('http://', adapter)
    return _session


def process_law(law):
    """
    Function to process each item from the item array. It does the following for each item.

    Returns the law's link on success, or None on failure (the failure is
    reported but does not abort the whole run).
    """
    zip_name = re.sub(r'\W+', '', law['link']) + '.zip'
    zip_path = os.path.join('./de_federal_raw/', zip_name)
    try:
        # Download the zip file
        item_response = get_session().get(law['link'], stream=True, timeout=60)
        item_response.raise_for_status()
        with open(zip_path, 'wb') as file_driver:
            for chunk in item_response.iter_content(chunk_size=8192):
                file_driver.write(chunk)
        # Unzip the file
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            for file_name in zip_ref.namelist():
                if file_name.endswith('.xml'):
                    zip_ref.extract(file_name, './de_federal_raw/')
        return law['link']
    except (requests.exceptions.RequestException, zipfile.BadZipFile, OSError) as exc:
        tqdm.write(f"Failed: {law['link']} ({exc})")
        return None
    finally:
        # Always clean up the zip, even on a partial/failed download.
        if os.path.exists(zip_path):
            os.remove(zip_path)


def main():
    """
    Download the XML file with all laws and run process_law for each one.
    """
    # Download the XML file
    response = requests.get('https://www.gesetze-im-internet.de/gii-toc.xml', timeout=10)

    # Parse the XML from the response text
    root = ET.fromstring(response.content)

    # Create an array of dictionaries
    item_array = []
    for item in root.findall('.//item'):
        title = item.find('title').text
        link = item.find('link').text
        item_dict = {'title': title, 'link': link}
        item_array.append(item_dict)

    # Create directory if it doesn't exist
    if not os.path.exists('./de_federal_raw'):
        os.makedirs('./de_federal_raw')

    # Set the number of items to process
    num_items_to_process = len(item_array)  # change this to control how many items to process
    print(f"Processing {num_items_to_process} items out of {len(item_array)} total items")

    # Initialize a Pool. Fewer workers than cores: this task is network-bound and
    # the server resets connections when hit by too many parallel requests.
    pool = multiprocessing.Pool(processes=NUM_WORKERS)
    print(f"Using {NUM_WORKERS} cores/processes in parallel")

    # Use Pool's map function to process the items in parallel
    failures = []
    with tqdm(total=num_items_to_process, desc="Processing files", dynamic_ncols=True) as pbar:
        for result in pool.imap_unordered(process_law, item_array[:num_items_to_process]):
            if result is None:
                failures.append(result)
            pbar.update()
    pool.close()
    pool.join()

    succeeded = num_items_to_process - len(failures)
    print(f"Done: {succeeded} succeeded, {len(failures)} failed.")


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
