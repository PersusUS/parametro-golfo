# Texto de prueba del BPB

Parte de Wikipedia del texto de prueba: artículos en es, ca, gl y eu creados entre octubre de 2025 y diciembre de 2026, después del volcado de FineWiki (agosto de 2025) y del último crawl de FineWeb-2 (abril de 2024). Los boletines de SASa se juntan aquí.

`data/final/` tiene un `bpb_{lang}.jsonl` por idioma (id, lang, domain, source, date, title, text; el BPB se calcula solo sobre `text`) y `manifest.json` con el sha256 de cada archivo y de cada documento. En `source` va el enlace a la revisión exacta (oldid). Licencia CC BY-SA 4.0.

| | es | ca | gl | eu |
|---|---|---|---|---|
| Documentos | 144 | 103 | 112 | 160 |
| Quitados por contaminación | 6 | 5 | 9 | 3 |
| FineWiki cruzado | 10 % | 23 % | 100 % | 100 % |
| FineWeb-2 cruzado | 0,05 % | 1,6 % | 10 % | 16 % |
| BPB de Salamandra-2B | 0,717 | 0,773 | 0,803 | 0,982 |

Un documento se quita si más del 1 % de sus 13-gramas aparece en FineWiki o en FineWeb-2. El detalle por documento está en `data/informe_{lang}.json`. Cuando esté fijada la muestra exacta de entrenamiento hay que repetir el cruce contra ella.

## Cómo se ha hecho

```bash
python3 scripts/descargar_wiki.py es 1000000 data/wiki_es.jsonl
uv run scripts/descontaminar.py data/wiki_es.jsonl data/informe_es.json 0.3 HuggingFaceFW/finewiki:data/eswiki HuggingFaceFW/fineweb-2:data/spa_Latn/train
python3 scripts/congelar.py 0.01 ca es gl eu
uv run scripts/bpb_referencia.py BSC-LT/salamandra-2b 1024
```

El BPB de referencia usa trozos de 1.024 tokens sin solapar.
