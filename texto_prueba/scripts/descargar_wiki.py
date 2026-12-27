"""Texto de prueba para el BPB: artículos de Wikipedia creados después del volcado de FineWiki.

FineWiki sale de los volcados HTML de agosto de 2025 y FineWeb-2 de Common Crawl hasta abril
de 2024, así que un artículo creado desde CORTE no puede estar en ninguno de los dos como
página de Wikipedia. Lo que sí puede haber es texto copiado de webs anteriores: eso lo mira
descontaminar.py.

Uso: python3 descargar_wiki.py LANG BYTES_OBJETIVO SALIDA.jsonl
"""
import json
import random
import re
import sys
import time
from datetime import datetime, timedelta, timezone

import requests

CORTE = datetime(2025, 10, 1, tzinfo=timezone.utc)
FIN = datetime(2026, 12, 20, tzinfo=timezone.utc)
MIN_BYTES_WIKITEXTO = 6000
MIN_CHARS_TEXTO = 1500
UA = "spanislm-heldout-bpb/0.1 (community research; read-only)"

# Secciones finales que no son prosa: desde la primera de estas se corta el artículo.
SECCIONES_FIN = {
    "es": ["Referencias", "Enlaces externos", "Véase también", "Notas", "Bibliografía", "Fuentes"],
    "ca": ["Referències", "Enllaços externs", "Vegeu també", "Notes", "Bibliografia"],
    "gl": ["Notas", "Véxase tamén", "Ligazóns externas", "Bibliografía", "Referencias"],
    "eu": ["Erreferentziak", "Kanpo estekak", "Ikus, gainera", "Oharrak", "Bibliografia", "Ikus ere"],
}
PREFIJOS_LISTA = ("Lista ", "Llista ", "Listaxe ", "Zerrenda", "Anexo:", "Annex:")

s = requests.Session()
s.headers["User-Agent"] = UA


def api(lang, **params):
    params.update(format="json", formatversion=2, maxlag=5)
    for intento in range(8):
        time.sleep(1)  # una petición por segundo, en serie
        r = s.get(f"https://{lang}.wikipedia.org/w/api.php", params=params, timeout=60)
        espera = r.status_code == 429 or r.status_code >= 500
        if not espera:
            r.raise_for_status()
            datos = r.json()
            espera = datos.get("error", {}).get("code") == "maxlag"
        if espera:
            time.sleep(int(r.headers.get("Retry-After", 10 * (intento + 1))))
            continue
        return datos
    raise RuntimeError(f"{lang}: la API sigue rechazando tras 8 intentos ({r.status_code})")


def candidatos(lang, rng):
    """500 creaciones de cada mes, empezando en un instante al azar de ese mes."""
    vistos = {}
    mes = CORTE
    while mes < FIN:
        siguiente = (mes.replace(day=28) + timedelta(days=4)).replace(day=1)
        inicio = mes + (min(siguiente, FIN) - mes) * rng.random()
        datos = api(lang, action="query", list="logevents", letype="create", lenamespace=0,
                    ledir="older", lestart=inicio.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    leend=mes.strftime("%Y-%m-%dT%H:%M:%SZ"), lelimit=500, leprop="title|timestamp")
        for e in datos["query"]["logevents"]:
            vistos.setdefault(e["title"], e["timestamp"])
        mes = siguiente
    return vistos


def filtrar(lang, titulos):
    """Da, en orden, los artículos que existen, no son redirección ni desambiguación y son largos."""
    for i in range(0, len(titulos), 50):
        datos = api(lang, action="query", prop="info|pageprops", ppprop="disambiguation",
                    titles="|".join(titulos[i:i + 50]))
        for p in datos["query"]["pages"]:
            if p.get("missing") or p.get("redirect") or "disambiguation" in p.get("pageprops", {}):
                continue
            if p["length"] < MIN_BYTES_WIKITEXTO or p["title"].startswith(PREFIJOS_LISTA):
                continue
            yield p["title"]


def limpiar(texto, lang):
    lineas = []
    for linea in texto.split("\n"):
        m = re.match(r"^(=+)\s*(.*?)\s*\1$", linea.strip())
        if m:
            if m.group(2) in SECCIONES_FIN[lang]:
                break
            continue  # los títulos de sección no son prosa
        linea = linea.strip()
        if linea:
            lineas.append(linea)
    return "\n".join(lineas)


def main():
    lang, objetivo, salida = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    rng = random.Random(f"spanislm-heldout-{lang}")
    creados = candidatos(lang, rng)
    titulos = sorted(creados)
    rng.shuffle(titulos)
    print(f"{lang}: {len(titulos)} creaciones candidatas", file=sys.stderr)
    total = 0
    with open(salida, "w", encoding="utf-8") as f:
        for titulo in filtrar(lang, titulos):
            if total >= objetivo:
                break
            datos = api(lang, action="query", prop="extracts|info", explaintext=1,
                        exsectionformat="wiki", titles=titulo)
            p = datos["query"]["pages"][0]
            texto = limpiar(p.get("extract", ""), lang)
            if len(texto) < MIN_CHARS_TEXTO:
                continue
            fila = {"lang": lang, "title": titulo, "created": creados[titulo],
                    "revid": p["lastrevid"], "url": f"https://{lang}.wikipedia.org/wiki/{titulo.replace(' ', '_')}",
                    "license": "CC BY-SA 4.0", "text": texto}
            f.write(json.dumps(fila, ensure_ascii=False) + "\n")
            total += len(texto.encode("utf-8"))
    print(f"{lang}: {total} bytes escritos en {salida}", file=sys.stderr)


if __name__ == "__main__":
    main()
