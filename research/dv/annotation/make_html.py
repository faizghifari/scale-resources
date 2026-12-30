"""Fill annotation items into template.html -> one self-contained HTML per language.

  make_html.py ITEMS_DIR OUT_DIR [BATCH]
ITEMS_DIR holds <lang>_items.json from features.py annot (the _key.json files stay private).
"""
import json
import sys
from pathlib import Path

NAMES = {"ban": "Bahasa Bali", "cbn": "Bahasa Cirebon", "min": "Bahasa Minang",
         "ace": "Bahasa Aceh", "bug": "Bahasa Bugis"}
NOTES = {"cbn": " (termasuk ragam Cirebon yang mirip bahasa Jawa)"}

if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    batch = sys.argv[3] if len(sys.argv) > 3 else "b1"
    tpl = (Path(__file__).parent / "template.html").read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    for lang, name in NAMES.items():
        f = src / f"{lang}_items.json"
        if not f.exists():
            continue
        items = json.loads(f.read_text(encoding="utf-8"))
        assert all(set(x) == {"id", "text"} for x in items), "items must carry no hidden metadata"
        html = (tpl.replace("__LANGNAME__", name).replace("__LANGNOTE__", NOTES.get(lang, ""))
                .replace("__LANG__", lang).replace("__BATCH__", batch)
                .replace("__ITEMS__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/")))
        p = out / f"anotasi_{lang}_{batch}.html"
        p.write_text(html, encoding="utf-8")
        print(p, len(items), "items")
