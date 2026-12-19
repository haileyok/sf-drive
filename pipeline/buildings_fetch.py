"""Extra downloads for the buildings: the newest assessor roll (year built, storeys, units, use)."""
import json
import urllib.parse
import urllib.request

from common import RAW

OUT = RAW / "sfgov" / "assessor.json"
COLS = ("parcel_number,property_location,use_code,property_class_code,number_of_stories,number_of_units,"
        "number_of_rooms,construction_type,year_property_built,property_area,lot_frontage,lot_depth,lot_area")


def main():
    if OUT.exists():
        print("assessor exists")
        return
    base = "https://data.sf.gov/resource/wv5m-vpq2.json?"

    def q(**kw):
        with urllib.request.urlopen(base + urllib.parse.urlencode({"$" + k: v for k, v in kw.items()}), timeout=300) as r:
            return json.load(r)

    year = q(select="max(closed_roll_year) as y")[0]["y"]
    rows, off = [], 0
    while True:
        page = q(select=COLS, where=f"closed_roll_year='{year}'", order="parcel_number", limit=50000, offset=off)
        rows += page
        off += 50000
        if len(page) < 50000:
            break
    OUT.write_text(json.dumps(rows))
    print(f"assessor roll {year}: {len(rows)} rows")


if __name__ == "__main__":
    main()
