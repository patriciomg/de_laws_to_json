"""
This function processes all XML laws in the folder ./de_federal_raw
and writes them to ./de_federal_json as individual JSON files.
Finally, it merges all JSON files to one ./de_federal.json file.
This script using multiprocessing using the available CPUs of your machine.

1) Create a virtual environment:
python3 -m venv ./.venv
source ./.venv/bin/activate

2) Install dependencies:
pip3 install bs4 lxml tiktoken tqdm

3) Run this script:
python3 process_de_laws.py
"""

import os
import json
from datetime import datetime
from bs4 import BeautifulSoup
from typing import Dict, Union, Optional
import re
import tiktoken
import copy
import multiprocessing
from tqdm import tqdm

# Constants
OUTPUT_FILENAME = 'de_federal'  # .json
XML_DIR_PATH = "./de_federal_raw"  # Folder must exist
JSON_DIR_PATH = "./de_federal_json"  # Folder must exist
FILE_FILTER = ('')  # ('BJNR002190897', 'BJNR119530979')
XML_FILENAMES = [f for f in os.listdir(XML_DIR_PATH) if f.endswith(FILE_FILTER+('.xml'))]

def remove_year_from_key(key):
    """Strip a trailing 4-digit year from a law key, e.g. 'UStG 1980' -> 'UStG'."""
    if key and isinstance(key[-4:], str) and key[-4:].isdigit():
        key = key[:-4].strip()
    return key


def compute_keys(metadaten):
    """
    Derive a law's key from its metadata.
    Returns (key_planned, key_stripped):
      key_planned  - jurabk (preferred) or amtabk, with year kept (e.g. 'UStG 1980')
      key_stripped - the same with a trailing year removed (e.g. 'UStG')
    The choice between the two is made centrally in main() once every file is
    known, so that collisions are resolved correctly (see main()).
    """
    key_planned = metadaten.get('jurabk', metadaten.get('amtabk'))
    # In rare cases, a law has multiple of these keys. In that case, we use the first one.
    while isinstance(key_planned, list):
        key_planned = key_planned[0]
    key_stripped = remove_year_from_key(key_planned) if key_planned else None
    return key_planned, key_stripped


def convert_xml_to_dict(element, expected_type: Optional[type] = None) -> Union[str, Dict]:
    """
    Function to recursively convert xml element and its children into dictionary.
    """
    if element.string:
        return element.string
    else:
        children_dict = {}
        for child in element.contents:
            if child.name:
                if child.name in children_dict:
                    if isinstance(children_dict[child.name], list):
                        children_dict[child.name].append(convert_xml_to_dict(child))
                    else:
                        children_dict[child.name] = [children_dict[child.name], convert_xml_to_dict(child)]
                else:
                    children_dict[child.name] = convert_xml_to_dict(child)
        # The final return should be a dict (when this function is not called by itself)
        if expected_type is not None and not isinstance(children_dict, expected_type):
            raise ValueError(f"Expected {expected_type} but got {type(children_dict)}")
        return children_dict


def num_tokens_from_string(string: str) -> int:
    """
    Function to count the number of tokens in a string
    https://github.com/openai/openai-cookbook/blob/main/examples/How_to_count_tokens_with_tiktoken.ipynb
    """
    encoding = tiktoken.get_encoding('cl100k_base')
    num_tokens = len(encoding.encode(string))
    return num_tokens


def process_file(filename):
    """
    For each XML file
    """
    # Read file
    file_path = os.path.join(XML_DIR_PATH, filename)
    with open(file_path, encoding="utf8") as file:
        file_content = file.read()

        # Init this to store unprocessed Absätze.
        unprocessed_absatze = []

        # Parse XML with BeautifulSoup
        soup = BeautifulSoup(file_content, "lxml-xml")

        """
        Law Metadata
        """
        output = {
            'meta': {
                'source': filename,
                'download_date': datetime.fromtimestamp(os.path.getctime(file_path)).strftime("%Y-%m-%d"),
                'title': '',
                'last_changed': '',
                'alt_title': '',
            },
            'metadaten': convert_xml_to_dict(soup.metadaten, dict),
            'norms': []
        }
        output['meta']['last_changed'] = output['metadaten'].get('ausfertigung-datum')
        try:
            output['meta']['title'] = soup.metadaten.langue.text
        except AttributeError:
            pass

        """
        Get the unique key (such as 'BGB') of each law/gesetz. We are jusing jurabk, but if it is not available, we use amtabk.
        It is not fully clear what these abbreviations mean, but likely:
        jurabk = Judicial abbreviation of the law.
        amtabk = Official (Amtliche) abbreviation of the law.
        We prefere jurabk over amtabk because it seems to be more common.

        We only compute the candidate keys here. The final choice between the
        year-stripped key (e.g. 'UStG') and the year-bearing one (e.g. 'UStG 1980')
        is made in main(): stripping the year is preferred, but only when it does
        not collide with another law. That decision needs to see every law at
        once, so it cannot happen here in a worker process (each worker only sees
        its own subset of files).
        """
        key_planned, key_stripped = compute_keys(output['metadaten'])

        alt_jurabk = output['metadaten'].get('jurabk')
        if (alt_jurabk):
            alt_jurabk = remove_year_from_key(alt_jurabk)
        alt_amtabk = output['metadaten'].get('amtabk')
        if (alt_amtabk):
            alt_amtabk = remove_year_from_key(alt_amtabk)

        # If both myjurabk and myamtabk are not None and not identical, print
        if alt_jurabk and alt_amtabk and alt_jurabk != alt_amtabk:
            # Save the one that is not key_planned to alt_title
            if alt_jurabk != key_planned:
                output['meta']['alt_title'] = str(alt_jurabk)
            else:
                output['meta']['alt_title'] = str(alt_amtabk)

        """
        Get the norms of the law
        """
        for law in soup.find_all('norm'):
            this_norm = {
                'meta': {},
                'paragraphs': []
            }

            """
            Norm Metadata
            """
            this_metadaten = convert_xml_to_dict(law.find('metadaten'), dict)

            # For now, Only process norms that start with §, Art, Artikel (everything else is e.g. Inhaltsverzeichnis, Anlage) (TODO)
            pattern_norm = r'(§+|Art|Artikel)\.?\s*'
            if isinstance(this_metadaten, dict) and this_metadaten.get('enbez') and re.match(pattern_norm, this_metadaten['enbez']):
                this_norm['meta'] = {
                    'norm_id': this_metadaten['enbez'],
                    'title': ''
                }
                try:
                    this_norm['meta']['title'] = law.find('metadaten').titel.text
                except AttributeError:
                    pass

                # Some laws have a "Gliederung", e.g. Art I, Art II. This would lead to duplicate titles if we ignore it
                # With this, it will look like this: Art I §1, Art II §1
                if this_metadaten.get('gliederungseinheit') and this_metadaten.get('gliederungseinheit').get('gliederungsbez'):
                    this_norm['meta']['norm_id'] = this_metadaten['gliederungseinheit']['gliederungsbez'] + ' ' + this_norm['meta']['norm_id']

                """
                Norm Content
                """
                if (law.find('textdaten') and law.find('textdaten').find('text') and law.find('textdaten').find('text').find('Content')):

                    """
                    Norm Content - P Tag (Absätze)
                    Wa want to put all Absätze in an array of paragraphs with their paragraph number.

                    Some paragraphs are numbered at the beginning of each paragraph, e.g. "(1) Die...".
                    Of those, sometimes a new P tag starts without a new number meaning it belongs to the previous paragraph.
                    For this logic, we need p_is_numbered so that we now that the paragraphs in the norm are numbered.

                    If a paragraph is not numbered, we will count ourselves with p_i.
                    """
                    this_content = law.find('textdaten').find('text').find('Content')
                    whitespace_pattern = r"\n\s+\n"  # Some paragraphs have a lot of whitespace which we will remove.
                    p_i = 0
                    p_is_numbered = False
                    for P in this_content.find_all('P', recursive=False):
                        # recursive=False so that we only get direct children (and e.g. not nested Ps such as in 'Revision' tags)
                        # Examples for laws with Revision tags: e.g. kstg § 34. Lambda e.g. bmelddav §5
                        p_i += 1
                        number = p_i
                        number_missing = False

                        # We want to check if the P tag has numbering in the beginning [(1) or 1]
                        # so that we can use it as it is more reliable then counting ourselves.
                        # However, we need to remove DL, Revision and table tags which sometimes also start with nubmers.
                        P_copy = copy.deepcopy(P)
                        for tag in P_copy.find_all(['DL', 'Revision', lambda t: t.name == 'entry' and t.get('colname') == 'col1']):
                            tag.decompose()
                        P_split = P_copy.text.split()  # We split the text at the first whitespace, leaving us with the first word.
                        # Now, we can identify the right number for the paragraph
                        if P_split:
                            first_part = P_split[0]
                            pattern_number = r"\b\d+[a-zA-Z]?\b"
                            # If the regex matches, we have a number (with optionally one letter, such as 1b)
                            match = re.search(pattern_number, first_part)
                            if match:  # If a match was found
                                number = match.group()  # Get the matched string
                                number = re.sub(r'\W+', '', number)  # Remove non-word characters (not a letter, digit)
                                p_is_numbered = True  # We now know that this norm has numbered paragraphs.

                                # Some laws have errors, e.g. BJNR048500995 § 6 has two (2).
                                # Therefore we need to check if we would add a duplicate. (TODO - optimize part)
                                for paragraph in this_norm['paragraphs']:
                                    number = str(number)
                                    if str(paragraph['meta']['paragraph_id']) == number:
                                        if bool(re.match(r'^\d+$', number)):
                                            number = int(number)
                                            number += 1
                                        else:
                                            number = str(number) + "_"
                                        break  # For now we're not correcting the wrong (2) at the beginning

                            # If we have not found a match, but previously did, this P tag continues the previous paragraph.
                            elif p_is_numbered:
                                number_missing = True
                                number = p_i-1
                            # If no match was found, the P has unumbered paragraphs and we will count ourselves.
                            else:
                                number = p_i

                        # Remove all SUP tags for now. Those are the little numbers in the text that refer to the sentence number (TODO).
                        for sup in P('SUP'):
                            sup.extract()

                        # This is our paragraph object that we will push to the paragraphs array.
                        # This configuration of get_text() strips all text of leading and ending whitespace
                        # and then puts all text togther separated by a whitespace.
                        p_obj = {
                            'meta': {
                                'paragraph_id': str(number),
                                'token': num_tokens_from_string(P.text)
                            },
                            'content': re.sub(whitespace_pattern, "\n\n", P.get_text(" ", strip=True))
                        }

                        # However, if the number in a numbered paragraph was missing, we will add the content to the previous paragraph.
                        if number_missing:
                            for paragraph in this_norm['paragraphs']:
                                if str(paragraph['meta']['paragraph_id']) == str(number):
                                    paragraph['meta']['token'] += p_obj['meta']['token']
                                    paragraph['content'] += " " + p_obj['content']
                                    break

                        # Otherwise, we have a new paragraph.
                        else:
                            """
                            We will now do a final check if the paragraph we want to push might be a duplicate.
                            We will go through all paragraphs of the current norm and check.
                            For example, indmeterprobv has § 3 twice, which leads to a duplicate.
                            Original: https://www.gesetze-im-internet.de/indmeterprobv/__3.html
                            Duplicate: https://www.gesetze-im-internet.de/indmeterprobv/__3_1.html
                            """
                            hard_duplicate = False
                            for norm in output['norms']:
                                if norm['meta']['norm_id'] == this_norm['meta']['norm_id']:
                                    for paragraph in norm['paragraphs']:
                                        if paragraph['meta']['paragraph_id'] == p_obj['meta']['paragraph_id']:
                                            # We found a duplicate
                                            hard_duplicate = True
                                            unprocessed_absatze.append(f"{filename} {key_planned} {this_norm['meta']['norm_id']} {number}")
                                            break
                            # Only if we don't have a duplicate, we will push this paragraph.
                            if not hard_duplicate:
                                this_norm['paragraphs'].append(p_obj)

                # Pushing the fully processed norm to the output dict.
                output['norms'].append(this_norm)

        """
        Law Finish
        """
        # Write the law's JSON, carrying both key candidates so that main() can do
        # the final (cross-file) key assignment and de-duplication in one process.
        if key_planned is not None and isinstance(key_planned, str) and len(key_planned) > 0:
            record = {
                'key_planned': key_planned,
                'key_stripped': key_stripped,
                'output': output,
                'unprocessed_absatze': unprocessed_absatze
            }
            filename_without_ending = filename.split('.')[0]
            file_path_json = os.path.join(JSON_DIR_PATH, f'{filename_without_ending}.json')
            # Write atomically (temp file + rename) so that a torn/interrupted
            # write under heavy parallel I/O can never leave a half-written file
            # for the merge step to read.
            tmp_path = f'{file_path_json}.{os.getpid()}.tmp'
            with open(tmp_path, 'w', encoding='utf8') as f:
                json.dump(record, f, ensure_ascii=False)
            os.replace(tmp_path, file_path_json)
        else:
            print(f"Could not find amtabk or jurabk for {filename}")


def main():
    """
    Process the XML files using multiprocessing
    """

    # Initialize a Pool with the number of available processors
    pool = multiprocessing.Pool(processes=multiprocessing.cpu_count())
    print(f"Using {multiprocessing.cpu_count()} cores/processes in parallel")

    # Processing the files with the process_file() function in parallel.
    # We are also updating a timer with tqdm.
    try:
        with tqdm(total=len(XML_FILENAMES), desc="Processing files", dynamic_ncols=True) as pbar:
            for _ in pool.imap_unordered(process_file, XML_FILENAMES):
                pbar.update()
    finally:
        pool.close()
        pool.join()

    """
    Write to JSON
    """
    print(f"Writing to {OUTPUT_FILENAME}.json ...")

    # Get all the JSON filenames in an array (sorted for deterministic output)
    JSON_FILENAMES = sorted(f for f in os.listdir(JSON_DIR_PATH) if f.endswith(FILE_FILTER+('.json')))

    # Load every per-file record produced by the workers.
    records = []
    all_unprocessed_absatze = []
    unreadable = []
    for filename in JSON_FILENAMES:
        file_path_json = os.path.join(JSON_DIR_PATH, filename)
        try:
            with open(file_path_json, encoding="utf8") as file:
                data = json.load(file)
        except (json.JSONDecodeError, OSError) as exc:
            # Should not happen now that writes are atomic, but never let a single
            # bad file silently drop laws or abort the whole merge.
            unreadable.append(filename)
            print(f"WARNING: could not read {filename} ({exc}) - skipping")
            continue
        records.append(data)
        if data['unprocessed_absatze']:
            all_unprocessed_absatze.append(data['unprocessed_absatze'])
    if unreadable:
        print(f"- {len(unreadable)} per-file JSON(s) were unreadable: {unreadable}")

    """
    Final key assignment and de-duplication (single process — sees every law).

    Strategy: prefer the year-stripped key (e.g. 'UStG'), but only use it when
    exactly one law maps to it. When several laws collapse to the same stripped
    key (e.g. 'RAG 1987', 'RAG 1991' -> 'RAG'), fall back to each law's
    year-bearing key to keep them distinct. Any remaining exact collisions
    (genuinely duplicate keys) get a numeric suffix so no law is ever dropped.
    """
    stripped_counts = {}
    for r in records:
        ks = r.get('key_stripped')
        if ks:
            stripped_counts[ks] = stripped_counts.get(ks, 0) + 1

    all_json = {}
    suffixed = 0
    for r in records:
        key_planned = r['key_planned']
        key_stripped = r['key_stripped']
        # Use the stripped key only if it is unique across all laws.
        final_key = key_stripped if (key_stripped and stripped_counts[key_stripped] == 1) else key_planned
        # Guarantee uniqueness so a collision never overwrites another law.
        if final_key in all_json:
            base = final_key
            i = 2
            while f"{base}_{i}" in all_json:
                i += 1
            final_key = f"{base}_{i}"
            suffixed += 1
        all_json[final_key] = r['output']

    if suffixed:
        print(f"- {suffixed} law(s) had a duplicate key and were given a numeric suffix")
    with open(f'{OUTPUT_FILENAME}.json', 'w') as f:
        json.dump(all_json, f, ensure_ascii=False)

    """
    Create Analysis of results
    """
    print("Analyzing results...")
    # Store all_unprocessed_absatze to a file
    with open(f'{OUTPUT_FILENAME}_unprocessed_absatze.txt', 'w') as f:
        for item in all_unprocessed_absatze:
            f.write("%s\n" % item)

    # Get all all_json_sources we have processed
    all_json_sources = set()
    for key in all_json:
        all_json_sources.add(all_json[key]['meta']['source'])

    # Store all all_json_sources that are not in XML_FILENAMES to a file
    with open(f'{OUTPUT_FILENAME}_missing_files.txt', 'w') as f:
        for item in XML_FILENAMES:
            if item not in all_json_sources:
                f.write("%s\n" % item)

    """
    Present results
    """

    print("--- STATS ---")
    print(f"- Written to JSON {len(all_json_sources)} / {len(XML_FILENAMES)} files")
    print(f"- {len(XML_FILENAMES) - len(all_json_sources)} missing files are written to {OUTPUT_FILENAME}_missing_files.txt'")
    print(f"- {len(all_unprocessed_absatze)} unprocessed Absätze are written to {OUTPUT_FILENAME}_unprocessed_absatze.txt'")
    print("--- DONE ---")


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
