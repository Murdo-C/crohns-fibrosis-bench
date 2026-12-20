"""Self-contained stdlib XLSX worksheet reader (zero external package or repo dependencies)."""
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_xlsx_sheet(path: Path, sheet_num: int) -> list[dict[str, str]]:
    """Return non-empty rows of xl/worksheets/sheet{sheet_num}.xml as {col_letter: str} dicts."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root_s = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root_s.findall("m:si", NS):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", NS)))
        root = ET.fromstring(z.read(f"xl/worksheets/sheet{sheet_num}.xml"))
        rows = []
        for row in root.findall(".//m:sheetData/m:row", NS):
            rd = {}
            for c in row.findall("m:c", NS):
                col = "".join(ch for ch in c.attrib["r"] if ch.isalpha())
                t = c.attrib.get("t")
                v_el = c.find("m:v", NS)
                is_el = c.find("m:is", NS)
                if v_el is not None and v_el.text is not None:
                    val = shared[int(v_el.text)] if t == "s" else v_el.text
                elif is_el is not None:
                    val = "".join(x.text or "" for x in is_el.findall(".//m:t", NS))
                else:
                    continue
                rd[col] = val
            if rd:
                rows.append(rd)
        return rows
