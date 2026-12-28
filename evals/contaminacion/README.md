# Contaminación por 13-gramas

Comprueba si el texto de una prueba aparece en un corpus de entrenamiento de Hugging Face. Se buscan 13-gramas de palabras tras normalizar con NFKC y pasar a minúsculas. Los parquet se leen por rangos, sin descargarlos.

- `extraer_bench.py` saca todos los ejemplos de las tareas de IberoBench del golfo (menos el split train) de una lengua.
- `descontaminar.py` cruza un `.jsonl` con `title` y `text` contra uno o varios orígenes y da, por documento, la fracción de sus 13-gramas que aparece. Si el origen guarda ids de tokens, los decodifica con el tokenizador que se le pase.

Necesita [uv](https://docs.astral.sh/uv/). El cruce contra el corpus completo lee 3,3 GB.

## Reproducir

```bash
for l in es ca gl eu; do uv run evals/contaminacion/extraer_bench.py $l bench_$l.jsonl; done
for l in es ca gl eu; do jq -c --arg l $l '.title = $l + "/" + .title' bench_$l.jsonl; done > bench_todo.jsonl
cat evals/bpb_heldout/data/bpb_*.jsonl | jq -c '{title: (.lang + "/" + .id), text}' > examen.jsonl

C=rubenfb23/parametro-golfo-train@afaac338583a34e7437504a26f2bfb12f7424285:data
T=tokens:tokenizer/spanislm-16k-baseline/tokenizer.json
uv run evals/contaminacion/descontaminar.py bench_todo.jsonl benchmarks_corpus.json 0 $C:$T
uv run evals/contaminacion/descontaminar.py examen.jsonl examen_corpus.json 0 $C:$T
```

## Resultados

En `resultados.json` están la cobertura de cada cruce y solo los documentos con alguna coincidencia. Todos los orígenes se leyeron completos.

| Cruce | Documentos | Con algún 13-grama | ≥ 20 % | ≥ 50 % |
|---|---|---|---|---|
| Examen v1.2 contra los 2.000.000 de bloques del golfo | 600 | 0 | 0 | 0 |
| Tareas de IberoBench contra los 2.000.000 de bloques | 54.753 | 43 | 2 | 0 |
| Tareas de IberoBench contra los candidatos de mid-training | 54.753 | 0 | 0 | 0 |

Las 43 coincidencias con el corpus son PAWS (27 es, 2 ca, 1 gl), Belebele (6 es, 1 ca) y XNLI (6 es). La mayor es un ejemplo de PAWS-es con el 27 %. COPA, XCOPA, MGSM, XStoryCloze y OpenBookQA no tienen ninguna.

Los candidatos de mid-training son EuroMultiSynth-Instruct (es, ca, gl, eu), Math-Enrich-Multilingual (es, ca) y StackOverflow en español de `HuggingFaceTB/stackexchange_2025_md`.

Las frases de COPA y XCOPA suelen tener menos de 13 palabras, así que este método apenas puede detectar copias en esas tareas.

## Material de terceros

`resultados.json` incluye, como ejemplo, hasta 3 de los 13-gramas encontrados en cada documento. Vienen de las tareas evaluadas, que conservan sus licencias.
