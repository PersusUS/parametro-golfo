# /// script
# dependencies = ["torch", "transformers", "accelerate"]
# ///
"""BPB de un modelo de HF sobre data/final/bpb_{lang}.jsonl.

Uso: uv run bpb_referencia.py MODELO CONTEXTO
BPB = suma de NLL en nats / (ln 2 * bytes UTF-8 del text). Cada documento se parte en trozos
seguidos de CONTEXTO tokens sin solapar; el primer token de cada trozo no se puntúa, así que
se suma solo la NLL de los tokens predichos y los bytes de todo el texto (cota superior leve).
"""
import json, math, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

modelo, contexto = sys.argv[1], int(sys.argv[2])
final = Path(__file__).resolve().parent.parent / "data/final"
tok = AutoTokenizer.from_pretrained(modelo)
lm = AutoModelForCausalLM.from_pretrained(modelo, torch_dtype=torch.bfloat16, device_map="cuda").eval()

resultado = {}
for lang in ["es", "ca", "gl", "eu"]:
    nats = bytes_ = 0.0
    for linea in open(final / f"bpb_{lang}.jsonl"):
        texto = json.loads(linea)["text"]
        ids = tok(texto, add_special_tokens=False)["input_ids"]
        if tok.bos_token_id is not None:
            ids = [tok.bos_token_id] + ids
        for i in range(0, len(ids) - 1, contexto):
            trozo = torch.tensor([ids[i:i + contexto + 1]], device="cuda")
            with torch.no_grad():
                ocultos = lm.model(trozo[:, :-1]).last_hidden_state[0]
                # Con 256k de vocabulario, los logits de todo el trozo no caben en 6 GB.
                for j in range(0, ocultos.shape[0], 128):
                    logits = lm.lm_head(ocultos[j:j + 128]).float()
                    nats += torch.nn.functional.cross_entropy(logits, trozo[0, 1 + j:1 + j + 128], reduction="sum").item()
        bytes_ += len(texto.encode("utf-8"))
    resultado[lang] = nats / (math.log(2) * bytes_)
    print(lang, round(resultado[lang], 4), flush=True)

resultado["ponderado_0.4_0.2"] = 0.4 * resultado["es"] + 0.2 * (resultado["ca"] + resultado["gl"] + resultado["eu"])
resultado["ponderado_0.7_0.1"] = 0.7 * resultado["es"] + 0.1 * (resultado["ca"] + resultado["gl"] + resultado["eu"])
print(json.dumps({"modelo": modelo, "contexto": contexto, **resultado}, indent=1))
