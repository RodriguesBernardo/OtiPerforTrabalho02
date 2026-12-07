# -*- coding: utf-8 -*-
"""Coleta do Relatorio 02: variantes do modelo medidas a 2 threads (alvo 2 vCPU).

    python roda_trabalho02.py            # coleta completa, n = 100 por variante
    python roda_trabalho02.py --cpus ""  # sem fixar afinidade de CPU

Saidas em artefatos/ (dados brutos, predicoes, resultados.json) e artefatos/modelos/.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

for _fluxo in (sys.stdout, sys.stderr):
    try:
        _fluxo.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

ARTEFATOS = "artefatos"
MODELOS = os.path.join(ARTEFATOS, "modelos")
ORCAMENTO_PP = 1.0
TOL_ATOL, TOL_RTOL = 1e-4, 1e-3          # tolerancia de equivalencia dos logits


def _args():
    ap = argparse.ArgumentParser(description="Coleta do M2 (Relatorio 02).")
    ap.add_argument("--n", type=int, default=100, help="amostras por variante (>= 100)")
    ap.add_argument("--rodadas", type=int, default=5, help="rodadas intercaladas")
    ap.add_argument("--threads", type=int, default=2, help="threads de torch e ORT (alvo: 2 vCPU)")
    ap.add_argument("--cpus", default="2,3",
                    help="afinidade de CPU (lista de CPUs logicas); vazio = sem afinidade")
    ap.add_argument("--memoria", default=None, help=argparse.SUPPRESS)
    return ap.parse_args()


ARGS = _args()

# Antes do import do torch, que cria o pool de threads.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = str(ARGS.threads)
CPUS = [int(c) for c in ARGS.cpus.split(",") if c.strip()]
if CPUS:
    import psutil
    psutil.Process().cpu_affinity(CPUS)

import warnings                                      # noqa: E402
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*quantize_per_tensor.*")

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402
import torch.nn as nn                                # noqa: E402

torch.set_num_threads(ARGS.threads)
torch.set_num_interop_threads(1)

from coleta import (ficha_ambiente, memoria_processo_mb, salvar_amostras,   # noqa: E402
                    salvar_predicoes)
from tartaruga import (CONTRATO, Bancada, TartarugaNet, avaliar_contrato,   # noqa: E402
                       custo_mensal, destilar, f1_macro, f1_por_classe, medir,
                       preprocess_rapido, replicas_para, resumo, sessao_onnx,
                       veredito_qualidade)

RESULTADOS: dict = {}


def titulo(texto):
    print("\n" + "=" * 78 + "\n" + texto + "\n" + "=" * 78)


# ---- Variantes
def _quantizar_torch(modelo):
    from torch.ao.quantization import quantize_dynamic
    return quantize_dynamic(modelo, {nn.Linear}, dtype=torch.qint8).eval()


def _exportar_onnx(modelo, caminho, din=4096):
    modelo.eval()
    torch.onnx.export(modelo, torch.zeros(1, din), caminho,
                      input_names=["entrada"], output_names=["logits"],
                      dynamic_axes={"entrada": {0: "lote"}, "logits": {0: "lote"}},
                      opset_version=17, dynamo=False)


def _quantizar_onnx(origem, destino):
    import logging
    from onnxruntime.quantization import QuantType, quantize_dynamic
    logging.getLogger().setLevel(logging.ERROR)
    quantize_dynamic(origem, destino, weight_type=QuantType.QInt8, per_channel=False)


ARQUIVOS = {
    "fp32": "fp32.pt",
    "int8_torch": "int8_torch.pt",
    "destilado_h512": "destilado_h512.pt",
    "destilado_h1024": "destilado_h1024.pt",
    "onnx_fp32": "fp32.onnx",
    "onnx_int8": "int8.onnx",
    "destilado_h512_onnx_int8": "destilado_h512_int8.onnx",
    "destilado_h1024_onnx_int8": "destilado_h1024_int8.onnx",
}
LARGURAS = (512, 1024)

DESCRICAO = {
    "fp32": "Modelo original do M1 (referência), PyTorch fp32, eval + no_grad",
    "int8_torch": "Quantização dinâmica int8 (torch.ao quantize_dynamic, nn.Linear, qint8 por tensor, motor oneDNN)",
    "destilado_h512": "Destilação: aluno 4096→512→512→512→4, T=4, α=0,7, 6 épocas, Adam lr 5e-4, cosseno, lote 64, dados de treino (2.400)",
    "destilado_h1024": "Destilação: aluno 4096→1024→1024→1024→4, mesmos hiperparâmetros",
    "onnx_fp32": "fp32 exportado para ONNX (opset 17, eixo de lote dinâmico), ONNX Runtime CPU",
    "onnx_int8": "ONNX fp32 + quantize_dynamic do ORT (pesos QInt8 por tensor, ativações uint8 dinâmicas)",
    "destilado_h512_onnx_int8": "Combinação: destilado h=512 → ONNX → quantize_dynamic do ORT (QInt8)",
    "destilado_h1024_onnx_int8": "Combinação: destilado h=1024 → ONNX → quantize_dynamic do ORT (QInt8)",
}

ORIGEM = {   # modelo contra o qual cada conversao de formato e conferida
    "onnx_fp32": "fp32", "onnx_int8": "fp32",
    "destilado_h512_onnx_int8": "destilado_h512", "destilado_h1024_onnx_int8": "destilado_h1024",
}


def construir(b):
    """Gera os artefatos das variantes (destilados ficam em cache)."""
    os.makedirs(MODELOS, exist_ok=True)
    cam = {k: os.path.join(MODELOS, v) for k, v in ARQUIVOS.items()}
    tempos = {}

    torch.save(b.modelo.state_dict(), cam["fp32"])
    tempos["fp32"] = 0.0

    t0 = time.perf_counter()
    q = _quantizar_torch(_copia(b.modelo))
    torch.save(q, cam["int8_torch"])          # modulo inteiro: carrega sem passar pelo fp32
    tempos["int8_torch"] = time.perf_counter() - t0

    for h in LARGURAS:
        nome = f"destilado_h{h}"
        t0 = time.perf_counter()
        if not os.path.exists(cam[nome]):
            aluno = destilar(b.modelo, b.X_treino, b.y_treino, h=h)
            torch.save(aluno.state_dict(), cam[nome])
        tempos[nome] = time.perf_counter() - t0

    t0 = time.perf_counter()
    _exportar_onnx(b.modelo, cam["onnx_fp32"])
    tempos["onnx_fp32"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    _quantizar_onnx(cam["onnx_fp32"], cam["onnx_int8"])
    tempos["onnx_int8"] = time.perf_counter() - t0

    for h in LARGURAS:
        nome = f"destilado_h{h}_onnx_int8"
        t0 = time.perf_counter()
        tmp = os.path.join(MODELOS, f"_destilado_h{h}_fp32.onnx")
        _exportar_onnx(carregar(f"destilado_h{h}")[0], tmp)
        _quantizar_onnx(tmp, cam[nome])
        os.remove(tmp)
        tempos[nome] = time.perf_counter() - t0
    return tempos


def _copia(modelo):
    import copy
    return copy.deepcopy(modelo).eval()


def carregar(nome):
    """Carrega a variante do disco: (objeto, "torch" | "onnx")."""
    caminho = os.path.join(MODELOS, ARQUIVOS[nome])
    if nome == "fp32":
        m = TartarugaNet()
        m.load_state_dict(torch.load(caminho, weights_only=True))
        return m.eval(), "torch"
    if nome == "int8_torch":
        m = torch.load(caminho, weights_only=False)   # arquivo gerado por nos
        return m.eval(), "torch"
    if nome.startswith("destilado_h") and caminho.endswith(".pt"):
        m = TartarugaNet(h=int(nome.split("_h")[1]))
        m.load_state_dict(torch.load(caminho, weights_only=True))
        return m.eval(), "torch"
    return sessao_onnx(caminho, threads=ARGS.threads), "onnx"


class Variante:
    def __init__(self, nome):
        self.nome = nome
        self.obj, self.tipo = carregar(nome)
        self.disco_mb = os.path.getsize(os.path.join(MODELOS, ARQUIVOS[nome])) / 1e6

    def logits(self, X, lote=256):
        X = X.numpy() if isinstance(X, torch.Tensor) else X
        saidas = []
        for i in range(0, len(X), lote):
            parte = X[i:i + lote]
            if self.tipo == "torch":
                with torch.no_grad():
                    saidas.append(self.obj(torch.from_numpy(parte)).numpy())
            else:
                saidas.append(self.obj.run(None, {"entrada": parte})[0])
        return np.concatenate(saidas)

    def so_modelo(self, x):
        """So o modelo, com o vetor de features pronto (1 x 4096)."""
        if self.tipo == "torch":
            with torch.no_grad():
                return int(self.obj(torch.from_numpy(x)).argmax(1).item())
        return int(self.obj.run(None, {"entrada": x})[0].argmax())

    def servir(self, texto):
        """Fim a fim: texto -> preprocess_rapido -> modelo."""
        return self.so_modelo(preprocess_rapido(texto)[None, :])


# ---- Medicao intercalada
def intercalado(variantes, entradas, rodadas, n_total, aquecimento=5):
    """Mesmos chamados para todas as variantes em cada rodada; a ordem gira."""
    n = -(-n_total // rodadas)
    acum = {nome: [] for nome, _ in variantes}
    for r in range(rodadas):
        ordem = variantes[r % len(variantes):] + variantes[:r % len(variantes)]
        if entradas is None:
            fatia = None
        else:
            ini = (r * (n + aquecimento)) % len(entradas)
            fatia = (list(entradas) * 2)[ini:ini + n + aquecimento]
        for nome, fn in ordem:
            acum[nome] += medir(fn, n=n, aquecimento=aquecimento, entradas=fatia)
    return acum


# ---- Memoria: um processo novo por variante
def modo_memoria(nome):
    antes = memoria_processo_mb()
    v = Variante(nome)
    with open(os.path.join(ARTEFATOS, "chamado_exemplo.txt"), encoding="utf-8") as f:
        v.servir(f.read())
    depois = memoria_processo_mb()
    print(json.dumps({"rss_antes_mb": antes["rss_mb"], "rss_depois_mb": depois["rss_mb"],
                      "pico_mb": depois["pico_mb"]}))


def medir_memoria(nomes):
    res = {}
    for nome in nomes:
        cmd = [sys.executable, os.path.abspath(__file__), "--memoria", nome,
               "--threads", str(ARGS.threads), "--cpus", ARGS.cpus]
        saida = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                               cwd=os.path.dirname(os.path.abspath(__file__)))
        linha = [l for l in saida.stdout.splitlines() if l.startswith("{")]
        if not linha:
            raise RuntimeError(f"memoria de {nome} falhou:\n{saida.stderr}")
        r = json.loads(linha[-1])
        r["delta_mb"] = r["rss_depois_mb"] - r["rss_antes_mb"]
        res[nome] = r
        print(f"  {nome:<22} RSS antes {r['rss_antes_mb']:7.1f} MB  depois "
              f"{r['rss_depois_mb']:7.1f} MB  (+{r['delta_mb']:6.1f})  pico {r['pico_mb']:7.1f} MB")
    return res


# ---- Principal
def main():
    os.makedirs(ARTEFATOS, exist_ok=True)
    t_inicio = time.perf_counter()

    titulo("FICHA DE AMBIENTE")
    ficha = ficha_ambiente(mostrar=True, extras={
        "threads_torch_fixado": ARGS.threads, "threads_interop_fixado": 1,
        "threads_ort": ARGS.threads, "afinidade_cpus": ARGS.cpus or "nenhuma",
        "motor_quantizado_torch": torch.backends.quantized.engine,
        "n_amostras": ARGS.n, "rodadas_intercaladas": ARGS.rodadas})
    with open(os.path.join(ARTEFATOS, "ficha_ambiente.txt"), "w", encoding="utf-8") as f:
        for k, v in ficha.items():
            f.write(f"{k:<24} {v}\n")
    RESULTADOS["ficha_ambiente"] = {k: str(v) for k, v in ficha.items()}

    titulo("ORCAMENTO DE QUALIDADE (registrado no M1, antes de otimizar)")
    RESULTADOS["orcamento"] = {"queda_max_pp": ORCAMENTO_PP, "n_verificacao": 4000,
                               "confianca": 0.95, "referencia": "fp32 original do M1"}
    print(f"  queda <= {ORCAMENTO_PP} p.p. de macro-F1, limite superior do IC 95%, "
          "4.000 chamados (b.verificacao())")

    titulo("PREPARANDO A BANCADA (modelo do M1, lido de artefatos/modelo.pt)")
    b = Bancada().preparar(cache=os.path.join(ARTEFATOS, "modelo.pt"))
    with open(os.path.join(ARTEFATOS, "chamado_exemplo.txt"), "w", encoding="utf-8") as f:
        f.write(b.exemplo)

    titulo("CONSTRUINDO AS VARIANTES")
    tempos = construir(b)
    nomes = list(ARQUIVOS)
    V = {nome: Variante(nome) for nome in nomes}
    for nome in nomes:
        print(f"  {nome:<22} {V[nome].disco_mb:8.2f} MB em disco  "
              f"(construcao {tempos[nome]:.1f} s)")

    # memoria
    titulo("MEMORIA DO PROCESSO (um processo novo por variante)")
    memoria = medir_memoria(nomes)

    # qualidade
    titulo("QUALIDADE NO CONJUNTO DE VERIFICACAO (4.000 chamados)")
    X_ver, y_ver = b.verificacao()
    logits = {nome: V[nome].logits(X_ver) for nome in nomes}
    preds = {nome: logits[nome].argmax(1) for nome in nomes}
    ref = preds["fp32"]
    f1_ref = f1_macro(y_ver, ref)
    print(f"  referencia fp32: macro-F1 = {f1_ref:.4f}\n")
    qualidade = {}
    for nome in nomes:
        salvar_predicoes(os.path.join(ARTEFATOS, f"predicoes_{nome}.csv"), y_ver, ref, preds[nome])
        if nome == "fp32":
            qualidade[nome] = {"f1": f1_ref, "f1_por_classe": f1_por_classe(y_ver, ref).tolist(),
                               "alteradas": 0}
            continue
        vq = veredito_qualidade(y_ver, ref, preds[nome], ORCAMENTO_PP, nome=nome)
        qualidade[nome] = {
            "f1": f1_macro(y_ver, preds[nome]),
            "f1_por_classe": f1_por_classe(y_ver, preds[nome]).tolist(),
            "alteradas": int(np.sum(preds[nome] != ref)), **vq}

    # equivalencia
    titulo(f"EQUIVALENCIA DE FORMATO/MOTOR (atol={TOL_ATOL}, rtol={TOL_RTOL}, logits)")
    equiv = {}
    for nome, origem in ORIGEM.items():
        a, c = logits[origem], logits[nome]
        equiv[nome] = {
            "origem": origem, "atol": TOL_ATOL, "rtol": TOL_RTOL,
            "allclose": bool(np.allclose(a, c, atol=TOL_ATOL, rtol=TOL_RTOL)),
            "dif_max": float(np.max(np.abs(a - c))),
            "dif_media": float(np.mean(np.abs(a - c))),
            "alteradas_vs_origem": int(np.sum(a.argmax(1) != c.argmax(1))),
            "alteradas_vs_fp32": int(np.sum(c.argmax(1) != ref)),
        }
        e = equiv[nome]
        print(f"  {nome:<22} vs {origem:<10} allclose={str(e['allclose']):<5} "
              f"dif.max={e['dif_max']:.2e}  alteradas={e['alteradas_vs_origem']}")

    # latencia
    titulo(f"LATENCIA INTERCALADA ({ARGS.threads} threads, n={ARGS.n}, {ARGS.rodadas} rodadas)")
    for v in V.values():                               # aquecimento global
        for t in b.textos_teste[:20]:
            v.servir(t)
    textos = b.textos_teste

    print("\n-- servico fim a fim, chamados variados --")
    fim_a_fim = [("baseline_M1 (preprocess_lento + modo treino)", b.responder_baseline)]
    fim_a_fim += [(nome, V[nome].servir) for nome in nomes]
    am_fim = intercalado(fim_a_fim, textos, ARGS.rodadas, ARGS.n)
    r_fim = {nome: resumo(nome, am) for nome, am in am_fim.items()}

    print("\n-- so o modelo, vetor de features pronto (chamado de exemplo) --")
    x = preprocess_rapido(b.exemplo)[None, :]
    so_mod = [(nome, (lambda v: (lambda: v.so_modelo(x)))(V[nome])) for nome in nomes]
    am_mod = intercalado(so_mod, None, ARGS.rodadas, ARGS.n)
    r_mod = {nome: resumo(nome, am) for nome, am in am_mod.items()}

    # contrato
    titulo("CONTRATO POR VARIANTE (p95 e throughput fim a fim; queda = limite sup. do IC)")
    contrato = {}
    for nome in nomes:
        r = r_fim[nome]
        tput = 1000.0 / r["p50"]
        queda = qualidade[nome].get("ic_sup_pp", 0.0)
        print(f"\n[{nome}]")
        ok = avaliar_contrato(p95_ms=r["p95"], throughput=tput,
                              artefato_mb=V[nome].disco_mb, queda_f1_pp=queda)
        contrato[nome] = {"p95_ms": r["p95"], "throughput_req_s": tput,
                          "artefato_mb": V[nome].disco_mb, "queda_ic_sup_pp": queda,
                          "replicas_pico": replicas_para(tput),
                          "custo_mensal_usd": custo_mensal(tput), "cumpre": bool(ok)}

    # hipotese IA
    titulo("HIPOTESE DA IA (registrada em hipotese_ia.md antes da coleta)")
    g_int8 = r_mod["fp32"]["p50"] / r_mod["int8_torch"]["p50"]
    g_ort = r_mod["int8_torch"]["p50"] / r_mod["onnx_int8"]["p50"]
    hip = {
        "1_artefato_int8_mb": {"previsto": "22-26 MB", "medido": V["int8_torch"].disco_mb,
                               "confirma": 22 <= V["int8_torch"].disco_mb <= 26},
        "2_ganho_modelo_int8_x": {"previsto": ">= 2,5x", "medido": g_int8, "confirma": g_int8 >= 2.5},
        "3_ic_sup_queda_int8_pp": {"previsto": "< 0,5", "medido": qualidade["int8_torch"]["ic_sup_pp"],
                                   "confirma": qualidade["int8_torch"]["ic_sup_pp"] < 0.5},
        "4_ort_int8_vs_torch_int8_x": {"previsto": ">= 1,3x", "medido": g_ort, "confirma": g_ort >= 1.3},
    }
    for k, d in hip.items():
        print(f"  {k:<30} previsto {d['previsto']:<10} medido {d['medido']:.2f}  "
              f"-> {'CONFIRMADA' if d['confirma'] else 'REFUTADA'}")

    # salvar
    amostras = {"fim_a_fim/" + k: v for k, v in am_fim.items()}
    amostras.update({"so_modelo/" + k: v for k, v in am_mod.items()})
    salvar_amostras(os.path.join(ARTEFATOS, "amostras.csv"), amostras)
    RESULTADOS.update({
        "variantes": {nome: {"descricao": DESCRICAO[nome], "arquivo": ARQUIVOS[nome],
                             "disco_mb": V[nome].disco_mb, "construcao_s": tempos[nome]}
                      for nome in nomes},
        "memoria": memoria, "qualidade": qualidade, "equivalencia": equiv,
        "latencia_fim_a_fim": r_fim, "latencia_so_modelo": r_mod,
        "contrato": contrato, "contrato_alvos": dict(CONTRATO), "hipotese_ia": hip,
        "protocolo": {"n": ARGS.n, "rodadas": ARGS.rodadas, "aquecimento_por_rodada": 5,
                      "aquecimento_global": 20, "threads": ARGS.threads, "cpus": ARGS.cpus,
                      "tolerancia": {"atol": TOL_ATOL, "rtol": TOL_RTOL}},
    })
    with open(os.path.join(ARTEFATOS, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump(RESULTADOS, f, indent=2, ensure_ascii=False, default=str)
    print(f"\ntempo total: {time.perf_counter() - t_inicio:.0f} s")


if __name__ == "__main__":
    if ARGS.memoria:
        modo_memoria(ARGS.memoria)
    else:
        main()
