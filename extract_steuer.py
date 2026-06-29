"""
Extract the tax laws relevant to a normal employee in NRW (income < 50k/year)
from the full ./de_federal.json into a smaller ./steuer_2026.json.

These are the laws governing the annual income-tax return
(Einkommensteuererklärung). Church tax (Kirchensteuer) is NRW state law and is
NOT part of de_federal.json (which only holds federal law), so it is not
included here.

Run:
python3 extract_steuer.py
"""

import json

INPUT_FILENAME = 'de_federal.json'
OUTPUT_FILENAME = 'steuer_2026.json'

# Keys as they appear in de_federal.json, with a short note on why each matters.
WANTED_KEYS = {
    'EStG': 'Einkommensteuergesetz - income tax (incl. Lohnsteuer), the core law',
    'EStDV': 'Einkommensteuer-Durchführungsverordnung - implementing regulation',
    'LStDV': 'Lohnsteuer-Durchführungsverordnung - wage-tax details',
    'SolZG 1995': 'Solidaritätszuschlaggesetz - solidarity surcharge',
    'AO': 'Abgabenordnung - general filing/procedure rules',
}


def main():
    with open(INPUT_FILENAME, encoding='utf8') as f:
        all_laws = json.load(f)

    selected = {}
    missing = []
    for key in WANTED_KEYS:
        if key in all_laws:
            selected[key] = all_laws[key]
        else:
            missing.append(key)

    with open(OUTPUT_FILENAME, 'w', encoding='utf8') as f:
        json.dump(selected, f, ensure_ascii=False)

    print(f"Wrote {len(selected)} laws to {OUTPUT_FILENAME}:")
    for key in selected:
        norms = len(selected[key]['norms'])
        title = selected[key]['meta']['title']
        print(f"  - {key:12} {title}  ({norms} norms)")
    if missing:
        print(f"\nNOT FOUND in {INPUT_FILENAME} (check the key spelling): {missing}")


if __name__ == '__main__':
    main()
