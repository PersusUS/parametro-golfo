"""Quita los documentos contaminados y escribe el texto de prueba en el formato de la config de SASa.

Formato: un JSONL por idioma (bpb_LANG.jsonl), un documento por línea con id, lang, domain,
source, date, title y text; y un manifest.json con el sha256 de cada archivo y de cada documento.

Uso: python3 congelar.py UMBRAL LANG [LANG ...]
  UMBRAL: fracción máxima de 13-gramas encontrados en los corpus para conservar un documento.
Lee data/wiki_LANG.jsonl y data/informe_LANG.json; escribe en data/final/.
"""
import hashlib
import json
import os
import re
import sys

INVISIBLES = re.compile("[\u200b\u200c\u200d\u200e\u200f\u2060\ufeff]")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    umbral, langs = float(sys.argv[1]), sys.argv[2:]
    os.makedirs("data/final", exist_ok=True)
    manifest = {"domain": "wikipedia", "license": "CC BY-SA 4.0",
                "criterio": "artículos de Wikipedia creados entre 2025-10-01 y 2026-12-20 (después del volcado "
                            "de FineWiki de agosto de 2025 y del último crawl de FineWeb-2, abril de 2024)",
                "umbral_13gramas": umbral, "files": {}}
    for lang in langs:
        docs = [json.loads(l) for l in open(f"data/wiki_{lang}.jsonl", encoding="utf-8")]
        informe = json.load(open(f"data/informe_{lang}.json", encoding="utf-8"))
        fraccion = {d["title"]: d["fraccion"] for d in informe["documentos"]}
        filas, quitados = [], []
        for d in docs:
            if fraccion[d["title"]] > umbral:
                quitados.append({"title": d["title"], "fraccion": fraccion[d["title"]]})
                continue
            filas.append({"id": f"wiki-{lang}-{d['revid']}", "lang": lang, "domain": "wikipedia",
                          "source": f"https://{lang}.wikipedia.org/w/index.php?oldid={d['revid']}",
                          "date": d["created"][:10], "title": d["title"], "text": INVISIBLES.sub("", d["text"])})
        lineas = [json.dumps(f, ensure_ascii=False) for f in filas]
        contenido = ("\n".join(lineas) + "\n").encode("utf-8")
        nombre = f"bpb_{lang}.jsonl"
        open(f"data/final/{nombre}", "wb").write(contenido)
        manifest["files"][nombre] = {
            "sha256": sha(contenido), "documentos": len(filas),
            "bytes_texto_utf8": sum(len(f["text"].encode("utf-8")) for f in filas),
            "docs": {f["id"]: sha(f["text"].encode("utf-8")) for f in filas},
            "quitados_por_contaminacion": quitados, "cobertura_descontaminacion": informe["cobertura"]}
        m = manifest["files"][nombre]
        print(lang, m["documentos"], "docs", m["bytes_texto_utf8"], "bytes, quitados", len(quitados), m["sha256"][:12])
    json.dump(manifest, open("data/final/manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
