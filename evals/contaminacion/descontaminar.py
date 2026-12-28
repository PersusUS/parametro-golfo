# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow", "huggingface_hub", "tokenizers==0.22.2"]
# ///
"""Busca 13-gramas del texto de prueba dentro de corpus de entrenamiento en Hugging Face.

Lee por rangos los row groups de los parquet (sin guardarlos en disco) y marca qué 13-gramas
del texto de prueba aparecen en el corpus. Escribe, por documento, la fracción de sus
13-gramas encontrada.

Uso: uv run descontaminar.py PRUEBA.jsonl INFORME.json PRESUPUESTO_GB ORIGEN [ORIGEN ...]
  ORIGEN = repo:ruta_dentro_del_repo[:col1+col2[:tokenizer.json]] (un parquet o una carpeta de
           parquets; columnas de texto a leer, por defecto text; si se da un tokenizer.json, las
           columnas son ids de tokens y se decodifican con él)
  PRESUPUESTO_GB = GB comprimidos de esas columnas que se leen de cada origen; 0 = todo
"""
import json
import random
import re
import sys
import unicodedata
from multiprocessing import Pool

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer

N = 13
PALABRA = re.compile(r"\w+")


def palabras(texto):
    return PALABRA.findall(unicodedata.normalize("NFKC", texto).lower())


def ngramas(ws):
    return {" ".join(ws[i:i + N]) for i in range(len(ws) - N + 1)}


def textos(valor):
    # Las columnas pueden ser anidadas, como los mensajes de un chat.
    if isinstance(valor, str):
        return [valor]
    if isinstance(valor, (list, tuple)):
        return [t for v in valor for t in textos(v)]
    if isinstance(valor, dict):
        return [t for v in valor.values() for t in textos(v)]
    return []


_NG = set()
_BI = set()


def _init(ng, bi):
    global _NG, _BI
    _NG, _BI = ng, bi


def _buscar(tarea):
    ruta, rgs, columnas, tokenizador = tarea
    tok = Tokenizer.from_file(tokenizador) if tokenizador else None
    fs = HfFileSystem()
    hallados = set()
    filas = nbytes = 0
    with fs.open(ruta, "rb", block_size=4 * 2**20) as f:
        pf = pq.ParquetFile(f)
        for lote in pf.iter_batches(batch_size=2000, row_groups=rgs, columns=columnas):
            filas += lote.num_rows
            nbytes += lote.nbytes
            valores = [lote.column(c).to_pylist() for c in columnas]
            if tok:
                valores = [tok.decode_batch(v) for v in valores]
            for fila in zip(*valores):
                ws = palabras("\n".join(textos(fila)))
                for i in range(len(ws) - N + 1):
                    # Filtro barato por las dos primeras palabras antes de montar el 13-grama.
                    if (ws[i], ws[i + 1]) in _BI:
                        g = " ".join(ws[i:i + N])
                        if g in _NG:
                            hallados.add(g)
    return hallados, filas, nbytes


def tareas(origen, presupuesto, rng):
    repo, ruta, *resto = origen.split(":")
    columnas = resto[0].split("+") if resto else ["text"]
    tokenizador = resto[1] if len(resto) > 1 else None
    fs = HfFileSystem()
    base = f"datasets/{repo}/{ruta}"
    ficheros = [base] if base.endswith(".parquet") else sorted(fs.glob(base.rstrip("/") + "/*.parquet"))
    n_ficheros = len(ficheros)
    if presupuesto and n_ficheros > 12:
        # Los índices de los 146 parquet de FineWeb-2 es no caben en RAM a la vez (unos 14 MB cada uno);
        # con una muestra el total se estima con la media por fichero.
        ficheros = rng.sample(ficheros, 12)
    grupos = []
    for fi in ficheros:
        with fs.open(fi, "rb") as f:
            meta = pq.ParquetFile(f).metadata
        idx = [i for i in range(meta.num_columns)
               if meta.row_group(0).column(i).path_in_schema.split(".")[0] in columnas]
        for rg in range(meta.num_row_groups):
            grupos.append((fi, rg, sum(meta.row_group(rg).column(i).total_compressed_size for i in idx)))
    rng.shuffle(grupos)
    total = sum(t for _, _, t in grupos) * n_ficheros / len(ficheros)
    elegidos, leido = {}, 0
    for fi, rg, tam in grupos:
        if presupuesto and leido + tam > presupuesto:
            continue
        elegidos.setdefault(fi, []).append(rg)
        leido += tam
    # Trozos de 10 row groups del mismo fichero: una apertura por trozo.
    lotes = [(fi, sorted(rgs)[i:i + 10], columnas, tokenizador) for fi, rgs in elegidos.items() for i in range(0, len(rgs), 10)]
    return lotes, leido, total


def main():
    prueba, informe, presupuesto_gb, *origenes = sys.argv[1:]
    presupuesto = int(float(presupuesto_gb) * 1e9)
    docs = [json.loads(l) for l in open(prueba, encoding="utf-8")]
    por_doc = [ngramas(palabras(d["text"])) for d in docs]
    todos = set().union(*por_doc)
    bigramas = {tuple(g.split(" ", 2)[:2]) for g in todos}
    print(f"{len(docs)} documentos, {len(todos)} 13-gramas distintos", file=sys.stderr)

    rng = random.Random("spanislm-descontaminar")
    hallados, cobertura = set(), []
    for origen in origenes:
        lista, leido, total = tareas(origen, presupuesto, rng)
        filas = bytes_texto = 0
        with Pool(4, initializer=_init, initargs=(todos, bigramas)) as pool:
            for h, n, b in pool.imap_unordered(_buscar, lista):
                hallados |= h
                filas += n
                bytes_texto += b
        cobertura.append({"origen": origen, "lotes": len(lista), "gb_comprimidos_leidos": round(leido / 1e9, 2),
                          "gb_comprimidos_total": round(total / 1e9, 2), "fraccion_leida": round(leido / total, 3),
                          "documentos_leidos": filas})
        print(f"{origen}: {leido / 1e9:.2f} de {total / 1e9:.2f} GB, {filas} documentos, "
              f"{len(hallados)} 13-gramas encontrados hasta ahora", file=sys.stderr)

    resultado = []
    for d, ng in zip(docs, por_doc):
        comun = ng & hallados
        resultado.append({"title": d["title"], "n13": len(ng), "n13_encontrados": len(comun),
                          "fraccion": round(len(comun) / len(ng), 4) if ng else 0.0,
                          "ejemplo": sorted(comun)[:3]})
    json.dump({"cobertura": cobertura, "documentos": resultado}, open(informe, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
