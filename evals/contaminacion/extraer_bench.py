# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow", "huggingface_hub"]
# ///
"""Saca el texto de las tareas de IberoBench del golfo para cruzarlo con descontaminar.py.

Datasets y configs copiados de los YAML de lm-evaluation-harness (spanish_bench, catalan_bench,
galician_bench, basque_bench, belebele, xstorycloze, mgsm). Se leen todos los splits que haya en la
conversión a parquet de Hugging Face menos train, o los archivos que se indican cuando el repo no
tiene conversión. Cada ejemplo es un documento con todos sus campos de texto.

Uso: uv run extraer_bench.py LANG SALIDA.jsonl
"""
import json
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

# (tarea, repo, config de la conversión a parquet) o (tarea, repo, [archivos del repo]).
TAREAS = {
    "es": [("copa", "BSC-LT/COPA-es", "default"), ("xstorycloze", "juletxara/xstory_cloze", ["spring2016.val.es.tsv.split_20_80_eval.tsv"]),
           ("openbookqa", "BSC-LT/openbookqa-es", "default"), ("xnli", "facebook/xnli", "es"),
           ("paws", "google-research-datasets/paws-x", "es"), ("belebele", "facebook/belebele", "spa_Latn"),
           ("mgsm", "juletxara/mgsm", "es")],
    "ca": [("copa", "projecte-aina/COPA-ca", "default"), ("xstorycloze", "projecte-aina/xstorycloze_ca", "ca"),
           ("openbookqa", "projecte-aina/openbookqa_ca", ["openbookqa_ca/test-00000-of-00001.parquet", "openbookqa_ca/validation-00000-of-00001.parquet"]),
           ("xnli", "projecte-aina/xnli-ca", ["data/test-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet"]),
           ("paws", "projecte-aina/PAWS-ca", ["data/test-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet"]),
           ("belebele", "facebook/belebele", "cat_Latn")],
    "gl": [("xstorycloze", "proxectonos/xstorycloze_gl", ["XStoryCloze_test_gl.tsv"]),
           ("openbookqa", "proxectonos/openbookqa_gl", ["openbookQA_dev.jsonl", "openbookQA_test.jsonl"]),
           ("xnli", "proxectonos/xnli_gl", ["xnli.test.gl.tsv"]), ("paws", "proxectonos/PAWS-gl", ["paws_gl_test.tsv"]),
           ("belebele", "proxectonos/belebele_gl", ["belebele_glg_Latn.jsonl"]), ("mgsm", "proxectonos/mgsm_gl", ["mgsm_gl_test.tsv"])],
    "eu": [("xcopa", "HiTZ/XCOPA-eu", ["xcopa_test.jsonl", "xcopa_validation.jsonl"]),
           ("xstorycloze", "juletxara/xstory_cloze", ["spring2016.val.eu.tsv.split_20_80_eval.tsv"]),
           ("xnli", "HiTZ/xnli-eu", ["xnli.dev.eu.tsv", "xnli.test.eu.tsv"]), ("paws", "HiTZ/PAWS-eu", ["paws-x.eu.test.jsonl"]),
           ("belebele", "facebook/belebele", "eus_Latn"), ("mgsm", "HiTZ/MGSM-eu", ["mgsm_test.jsonl"])],
}


def leer(fs, ruta):
    if ruta.endswith(".parquet"):
        return pq.read_table(fs.open(ruta, "rb")).to_pylist()
    lineas = fs.open(ruta, "r", encoding="utf-8").read().splitlines()
    if ruta.endswith(".jsonl"):
        return [json.loads(l) for l in lineas if l.strip()]
    return [l.split("\t") for l in lineas if l.strip()]


def textos(valor):
    if isinstance(valor, str):
        return [valor]
    if isinstance(valor, list):
        return [t for v in valor for t in textos(v)]
    if isinstance(valor, dict):
        return [t for v in valor.values() for t in textos(v)]
    return []


def main():
    lang, salida = sys.argv[1], sys.argv[2]
    fs = HfFileSystem()
    with open(salida, "w", encoding="utf-8") as out:
        for tarea, repo, fuente in TAREAS[lang]:
            if isinstance(fuente, list):
                rutas = [f"datasets/{repo}/{a}" for a in fuente]
            else:
                rutas = [r for r in sorted(fs.glob(f"datasets/{repo}@refs%2Fconvert%2Fparquet/{fuente}/*/*.parquet"))
                         if r.split("/")[-2] != "train"]
            if not rutas:
                raise SystemExit(f"{repo} ({fuente}): no hay archivos")
            for ruta in rutas:
                split = ruta.split("/")[-2] if not isinstance(fuente, list) else ruta.split("/")[-1]
                filas = leer(fs, ruta)
                for i, fila in enumerate(filas):
                    texto = "\n".join(textos(fila))
                    out.write(json.dumps({"title": f"{tarea}/{split}/{i}", "text": texto}, ensure_ascii=False) + "\n")
                print(f"{lang} {tarea} {split}: {len(filas)} ejemplos", file=sys.stderr)


if __name__ == "__main__":
    main()
