import copy
import json
import sys

import docx

BASE = sys.argv[1]
R = json.load(open(BASE + "/artefatos/resultados.json", encoding="utf-8"))
M1 = json.load(open(BASE + "/../OtiTrabalho01/artefatos/resultados.json", encoding="utf-8"))
d = docx.Document(BASE + "/Relatório 02 - Template.docx")
P = list(d.paragraphs)
T = d.tables


def f(x, n=2, sinal=False):
    s = f"{x:+.{n}f}" if sinal else f"{x:.{n}f}"
    return s.replace("-", "−").replace(".", ",")


def mil(x):
    return f"{x:,.0f}".replace(",", ".")


def cel(c, texto, negrito=False):
    p = c.paragraphs[0]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    run = p.add_run(texto)
    run.bold = negrito


def linhas(t, n):
    """Garante n linhas de dados (fora o cabeçalho), copiando a última."""
    while len(t.rows) - 1 < n:
        t._tbl.append(copy.deepcopy(t.rows[-1]._tr))
    while len(t.rows) - 1 > n:
        t._tbl.remove(t.rows[-1]._tr)


def preencher(t, dados):
    linhas(t, len(dados))
    for i, linha in enumerate(dados, start=1):
        for j, v in enumerate(linha):
            cel(t.rows[i].cells[j], v)


def rotulo(p, texto):
    """Completa um parágrafo que já tem o rótulo em negrito."""
    p.add_run(" " + texto[0].upper() + texto[1:])


def depois(p, texto, rot=None, estilo=None):
    """Novo parágrafo logo após p (mesmo estilo, ou `estilo`); devolve o novo parágrafo."""
    novo = copy.deepcopy(p._p)
    for r in list(novo):
        if r.tag.endswith("}r") or r.tag.endswith("}hyperlink"):
            novo.remove(r)
    p._p.addnext(novo)
    q = docx.text.paragraph.Paragraph(novo, p._parent)
    if estilo is not None:
        q.style = estilo
    if rot:
        q.add_run(rot).bold = True
        q.add_run(" " + texto[0].upper() + texto[1:])
    else:
        q.add_run(texto)
    return q


def texto_vazio(p, texto, rot=None):
    if rot:
        p.add_run(rot).bold = True
        p.add_run(" " + texto[0].upper() + texto[1:])
    else:
        p.add_run(texto)
    return p


NOMES = {
    "baseline_M1 (preprocess_lento + modo treino)": "baseline do M1 (preprocess_lento + modo treino)",
    "fp32": "fp32 original (referência)",
    "int8_torch": "int8 dinâmico (PyTorch)",
    "destilado_h512": "destilado h=512 (PyTorch fp32)",
    "destilado_h1024": "destilado h=1024 (PyTorch fp32)",
    "onnx_fp32": "ONNX fp32 (ONNX Runtime)",
    "onnx_int8": "ONNX int8 dinâmico (ONNX Runtime)",
    "destilado_h512_onnx_int8": "destilado h=512 + ONNX int8 (combinação)",
    "destilado_h1024_onnx_int8": "destilado h=1024 + ONNX int8 (combinação)",
}
LF, LM, Q, EQ, C, MEM, VAR = (R["latencia_fim_a_fim"], R["latencia_so_modelo"], R["qualidade"],
                              R["equivalencia"], R["contrato"], R["memoria"], R["variantes"])
ESC = "destilado_h1024_onnx_int8"
BL = "baseline_M1 (preprocess_lento + modo treino)"
AQ = "20 + 5 por rodada"


def tput(r):
    return 1000.0 / r["p50"]


def pmc(p):
    """p-valor do McNemar: abaixo de 0,001 vira "< 0,001"."""
    return "< 0,001" if p < 0.001 else f(p, 3)


CORPO = P[4].style  # estilo de texto do template ("normal")


def cabe_na_pagina(t, pesos=None):
    """Redistribui as colunas para a largura útil da página (add_column estoura a margem)."""
    from docx.oxml.ns import qn
    from docx.shared import Emu
    s = d.sections[0]
    util = s.page_width - s.left_margin - s.right_margin
    n = len(t.columns)
    pesos = pesos or [1] * n
    larg = [Emu(int(util * p / sum(pesos))) for p in pesos]
    for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), larg):
        gc.set(qn("w:w"), str(int(w.twips)))
    for row in t.rows:
        for c, w in zip(row.cells, larg):
            c.width = w


# ---------------------------------------------------------------- cabeçalho
cel(T[0].rows[1].cells[1], "Bernardo Gostenski Rodrigues (individual)")
cel(T[0].rows[2].cells[1], "https://github.com/RodriguesBernardo/OtiPerforTrabalho02")
cel(T[0].rows[3].cells[1], "05/12/2026")

# ---------------------------------------------------------------- 0. síntese
e, ref, bl = C[ESC], LF["fp32"], LF[BL]
q = Q[ESC]
s0 = depois(P[2], (
    f"sim, com uma variante. O modelo destilado para uma rede 2,5x mais estreita (h=1024), convertido "
    f"para ONNX e quantizado em int8, cumpre as cinco dimensões do contrato na configuração do cliente "
    f"(2 threads): p95 fim a fim de {f(e['p95_ms'])} ms (alvo ≤ 4), {e['throughput_req_s']:.0f} req/s "
    f"por réplica (≥ 400), artefato de {f(e['artefato_mb'])} MB (≤ 30) e custo de US$ "
    f"{e['custo_mensal_usd']:.0f}/mês com 1 réplica (≤ 150)."), "Dá para atender o cliente on-premise?", CORPO)
s1 = depois(s0, (
    f"frente ao modelo original servido do jeito certo (fp32, p95 {f(ref['p95'])} ms), a latência p95 cai "
    f"{f(ref['p95'] / e['p95_ms'], 1)}x; frente ao serviço como estava no Trabalho 01 (p95 {f(bl['p95'])} ms "
    f"nesta máquina a 2 threads), {f(bl['p95'] / e['p95_ms'], 1)}x. O modelo, que levava {f(LM['fp32']['p50'])} ms, "
    f"passou a {f(LM[ESC]['p50'])} ms; o que sobra do tempo é o pré-processamento do texto."),
    "Quanto se ganha?", CORPO)
s2 = depois(s1, (
    f"macro-F1 de {f(Q['fp32']['f1'], 4)} para {f(q['f1'], 4)} nos 4.000 chamados de verificação: queda de "
    f"{f(q['queda_pp'])} p.p., com IC de 95% entre {f(q['ic_inf_pp'])} e {f(q['ic_sup_pp'])} p.p. Fica DENTRO "
    f"do orçamento de 1,0 p.p., mas a queda é real (McNemar p = {f(q['mcnemar']['p_valor'], 3)}) e concentrada "
    f"em P2 (−{f((Q['fp32']['f1_por_classe'][1] - q['f1_por_classe'][1]) * 100)} p.p. de F1)."),
    "Quanto custa em qualidade?", CORPO)
oi = C["onnx_int8"]
depois(s2, (
    f"se o cliente não aceitar perda de qualidade nenhuma, a alternativa é só quantizar o modelo original "
    f"no ONNX Runtime: queda estatisticamente nula (IC até {f(Q['onnx_int8']['ic_sup_pp'])} p.p.), "
    f"{f(oi['artefato_mb'])} MB e p95 de {f(oi['p95_ms'])} ms, mas {oi['throughput_req_s']:.0f} req/s por "
    f"réplica, abaixo dos 400. Na nuvem bastariam 2 réplicas (US$ {oi['custo_mensal_usd']:.0f}/mês, dentro do "
    f"teto de custo), mas on-premise o cliente tem uma única máquina de 2 vCPU: uma segunda réplica nela "
    f"disputaria os mesmos 2 núcleos e não dobraria a capacidade. Essa alternativa exige uma segunda máquina "
    f"ou aceitar {oi['throughput_req_s']:.0f} req/s no pico. A destilação mais agressiva (h=512) é a mais "
    f"rápida, mas estoura o orçamento de qualidade."), "Alternativa sem perda:", CORPO)

# ---------------------------------------------------------------- 1. ponto de partida
m1 = M1["baseline"]["entradas_variadas"]
preencher(T[1], [
    ["baseline M1, medido no Trabalho 01 (4 threads, sem afinidade)", "100", "10",
     f(m1["p50"]), f(m1["p95"]), f(m1["cv"], 1), f"{tput(m1):.0f}"],
    ["baseline M1 refeito: 2 threads, 2 CPUs (alvo do cliente)", "100", AQ,
     f(bl["p50"]), f(bl["p95"]), f(bl["cv"], 1), f"{tput(bl):.0f}"],
    ["referência fp32: pré-processamento rápido + modelo em eval (2 threads)", "100", AQ,
     f(ref["p50"]), f(ref["p95"]), f(ref["cv"], 1), f"{tput(ref):.0f}"],
])
texto_vazio(P[4], (
    "Refeito porque o alvo mudou: o Trabalho 01 mediu com 4 threads numa máquina de 12 CPUs lógicas; o "
    "cliente roda em 2 vCPU. Mesmo protocolo do Trabalho 01 (chamados variados de b.textos_teste, p50/p95/CV, "
    "req/s = 1000/p50), agora com o processo preso a 2 CPUs lógicas e 2 threads. O baseline ficou "
    f"{f(bl['p50'] / m1['p50'])}x mais lento que no Trabalho 01. A referência das variantes é o mesmo "
    "modelo fp32 do Trabalho 01 (artefatos/modelo.pt, macro-F1 0,9152 no teste), servido com o "
    "pré-processamento otimizado e em modo de inferência: assim a diferença medida em cada variante vem só "
    "do modelo ou do motor. Os pesos não mudaram."))

fa = R["ficha_ambiente"]
for i, v in enumerate([
    "Máquina própria, simulando o alvo de 2 vCPU: afinidade do processo fixada nas CPUs lógicas 2 e 3 "
    "(psutil.cpu_affinity) e 2 threads em PyTorch e ONNX Runtime",
    "Intel Core i5-10400F @ 2,90 GHz: 6 núcleos físicos, 12 lógicos (SSE4.2, AVX, AVX2, FMA3; sem AVX-512 "
    "nem VNNI). Processo limitado a 2 CPUs lógicas",
    "15,9 GB na máquina (o alvo tem 4 GB; maior pico de processo medido: "
    f"{max(m['pico_mb'] for m in MEM.values()):.0f} MB)",
    "Windows 11 Pro (10.0.26300)",
    fa["python"],
    f"torch {fa['torch']} / numpy {fa['numpy']} / numba {fa['numba']} / onnxruntime {fa['onnxruntime']} "
    f"(onnx {fa['onnx']}); motor quantizado do PyTorch: {fa['motor_quantizado_torch']}",
    "torch.set_num_threads(2), interop 1, OMP_NUM_THREADS = MKL_NUM_THREADS = 2; ONNX Runtime com "
    f"intra_op = 2, inter_op = 1 e sem spin-wait. CPU ocupada em {f(float(fa['cpu_ocupada_pct']), 1)}% no início.",
], start=1):
    cel(T[2].rows[i].cells[1], v)
texto_vazio(P[6], "Ficha completa em artefatos/ficha_ambiente.txt.")

cel(T[3].rows[1].cells[0], "1,0 p.p. de macro-F1 (limite superior do IC da queda)")
cel(T[3].rows[1].cells[1], "4.000 chamados (b.verificacao(), semente 43, nunca usados no treino)")
cel(T[3].rows[1].cells[2], "95% (bootstrap pareado, 2.000 reamostras) + McNemar exato")
texto_vazio(P[8], (
    "Registrado no Trabalho 01 em 05/12/2026, antes de qualquer otimização. Referência fixa: o modelo fp32 "
    f"original, com macro-F1 de {f(Q['fp32']['f1'], 4)} no conjunto de verificação, medido nesta máquina."))
larg = {k: Q[k]["ic_sup_pp"] - Q[k]["ic_inf_pp"] for k in Q if k != "fp32" and Q[k]["alteradas"] > 0}
rotulo(P[9], (
    "a largura do IC cai com a raiz de n. Com os 800 chamados de teste, o IC de 95% da queda tem cerca de "
    "2,5 p.p. de largura, mais que o orçamento inteiro: qualquer variante que mude a saída sairia "
    "inconclusiva. Com 4.000 (5x mais), a largura cai cerca de √5 ≈ 2,2x. Medido aqui: os ICs ficaram com "
    f"{f(min(larg.values()))} a {f(max(larg.values()))} p.p. de largura, estreitos o bastante para que todas as "
    "variantes saíssem com veredito DENTRO ou FORA, nenhuma inconclusiva."))

# ---------------------------------------------------------------- 2. compressão
def mem(k):
    m = MEM[k]
    return f"+{m['delta_mb']:.0f} (pico {m['pico_mb']:.0f})"


preencher(T[4], [
    ["fp32 original (referência)", "MLP 4096→2560→2560→2560→4, 23,6 M parâmetros",
     "Ponto de comparação. Viola o artefato (94 MB > 30) e o p95.", f(VAR["fp32"]["disco_mb"]), mem("fp32")],
    ["int8 dinâmico (PyTorch)",
     "torch.ao.quantization.quantize_dynamic nas nn.Linear, qint8 por tensor; ativações quantizadas em "
     "tempo de execução; sem calibração e sem retreino",
     "Em lote 1 o modelo é limitado por memória (lê 94 MB de pesos por chamado e faz pouca conta sobre "
     "eles) e era 1/3 do tempo no Trabalho 01. int8 corta 4x os bytes e é o caminho mais curto para o "
     "limite de 30 MB sem mexer na qualidade.", f(VAR["int8_torch"]["disco_mb"]), mem("int8_torch")],
    ["destilado h=512",
     "aluno 4096→512→512→512→4 (2,63 M parâmetros); T = 4, α = 0,7; 6 épocas, Adam lr 5e-4 com cosseno, "
     "lote 64; só os 2.400 chamados de treino",
     "Ataca latência e tamanho juntos: 9x menos parâmetros. Sem a destilação, o p95 fica preso ao custo do "
     "modelo largo. Exige retreino, com risco para o orçamento.", f(VAR["destilado_h512"]["disco_mb"]),
     mem("destilado_h512")],
    ["destilado h=1024",
     "aluno 4096→1024→1024→1024→4 (6,30 M parâmetros); mesmos hiperparâmetros e dados; 16 s de treino",
     "Largura intermediária, testada depois que h=512 estourou o orçamento: menos compressão em troca de "
     "qualidade, ainda abaixo de 30 MB mesmo em fp32.", f(VAR["destilado_h1024"]["disco_mb"]),
     mem("destilado_h1024")],
    ["int8 dinâmico (ONNX Runtime)",
     "onnxruntime.quantization.quantize_dynamic sobre o ONNX fp32: pesos QInt8 por tensor, ativações uint8 "
     "em tempo de execução; sem calibração e sem retreino",
     "Mesma quantização da linha do PyTorch, no motor ONNX Runtime (seção 3), cujos kernels int8 são mais "
     "rápidos em lote 1 nesta CPU.", f(VAR["onnx_int8"]["disco_mb"]), mem("onnx_int8")],
    ["destilado h=512 + ONNX int8 (combinação)",
     "destilado h=512 exportado para ONNX e quantizado como na linha anterior",
     "Junta as duas alavancas: menos parâmetros (destilação) e menos bytes por parâmetro (int8).",
     f(VAR["destilado_h512_onnx_int8"]["disco_mb"]), mem("destilado_h512_onnx_int8")],
    ["destilado h=1024 + ONNX int8 (combinação, escolhida)",
     "destilado h=1024 exportado para ONNX e quantizado como acima",
     "Junta as duas alavancas mantendo a largura que cabe no orçamento de qualidade.",
     f(VAR[ESC]["disco_mb"]), mem(ESC)],
])
cel(T[4].rows[0].cells[4], "Memória (MB): RSS ao carregar + 1 inferência (pico do processo)")
texto_vazio(P[11], (
    "Disco: tamanho do arquivo salvo em artefatos/modelos/. Memória: memoria_processo_mb() num processo novo "
    "por variante, antes e depois de carregar o modelo e responder um chamado (o processo com torch "
    f"importado parte de ~{MEM['fp32']['rss_antes_mb']:.0f} MB). O fp32 ocupa ~2x o tamanho dos pesos porque "
    "o modelo é criado com pesos aleatórios antes de carregar os salvos. A conversão para ONNX sem quantizar "
    f"(seção 3) não comprime: {f(VAR['onnx_fp32']['disco_mb'])} MB em disco e {mem('onnx_fp32')} MB de "
    "memória. O ajuste da destilação usa só os "
    "dados de treino; nenhuma técnica usou rótulos da verificação. Pruning não foi usado: o não estruturado "
    "não reduz latência em CPU sem kernel esparso, e a destilação já cobre a redução de largura."))

# ---------------------------------------------------------------- 3. formato ou motor
rotulo(P[13], (
    f"torch.onnx.export (exportador TorchScript, dynamo=False), opset 17, eixo de lote dinâmico; onnx "
    f"{fa['onnx']}; onnxruntime {fa['onnxruntime']} com CPUExecutionProvider, intra_op = 2, inter_op = 1, "
    "allow_spinning = 0 (sessao_onnx da bancada). Quantização no próprio ORT: "
    "onnxruntime.quantization.quantize_dynamic(weight_type=QInt8, per_channel=False): pesos int8, ativações "
    "uint8 quantizadas em tempo de execução (MatMulInteger), sem calibração. Equivalência conferida nos "
    "logits dos 4.000 chamados de verificação, contra o modelo PyTorch de origem, com tolerância declarada "
    "np.allclose(atol=1e-4, rtol=1e-3). As predições alteradas são contadas contra a origem e contra o "
    "fp32 original."))
t5 = T[5]
t5.add_column(t5.columns[-1].width)
preencher(t5, [
    [f"{NOMES[k]} vs {NOMES[e_['origem']].split(' (')[0]}", "atol 1e-4, rtol 1e-3",
     f"{'Sim' if e_['allclose'] else 'Não'} (dif. máx. " + f"{e_['dif_max']:.1e}".replace(".", ",") + ")",
     f"{e_['alteradas_vs_origem']} de 4.000", f"{e_['alteradas_vs_fp32']} de 4.000"] for k, e_ in EQ.items()])
cel(t5.rows[0].cells[3], "Predições alteradas vs origem", True)
cel(t5.rows[0].cells[4], "Predições alteradas vs fp32 original", True)
cabe_na_pagina(t5, [3.2, 1.6, 2, 1.6, 1.6])
texto_vazio(P[14], (
    "A conversão de formato sozinha é exata: o ONNX fp32 reproduz o PyTorch até 1,9e-6, sem nenhuma "
    "predição alterada. As versões int8 não passam na tolerância do fp32, e nem deveriam: arredondar os pesos "
    "para 8 bits muda os logits em até ~0,2. Para elas, a equivalência que importa é a de predição (a "
    "quantização muda a classe de 7 a 8 chamados em 4.000) e a não-regressão da seção 5. Contra o fp32 "
    f"original, as combinações mudam {EQ['destilado_h512_onnx_int8']['alteradas_vs_fp32']} e "
    f"{EQ['destilado_h1024_onnx_int8']['alteradas_vs_fp32']} predições: quase tudo vem da destilação, não da "
    "conversão. Em velocidade, o ONNX Runtime fp32 não "
    f"ganhou do PyTorch (p50 {f(LF['onnx_fp32']['p50'])} vs {f(LF['fp32']['p50'])} ms, com cauda maior): o "
    "ganho do motor aparece no int8, onde os kernels do ORT são muito mais rápidos que os do PyTorch "
    f"(modelo: {f(LM['onnx_int8']['p50'])} vs {f(LM['int8_torch']['p50'])} ms)."))

# ---------------------------------------------------------------- 4. ganho medido
ordem = [BL] + list(VAR)
preencher(T[6], [[NOMES[k], str(LF[k]["n"]), AQ, f(LF[k]["p50"]), f(LF[k]["p95"]), f(LF[k]["cv"], 1),
                  f"{tput(LF[k]):.0f}"] for k in ordem])
p16 = texto_vazio(P[16], (
    "Serviço fim a fim (texto → pré-processamento → modelo → classe), chamados variados, medição intercalada: "
    "5 rodadas de 20 amostras por variante, todas as variantes com os mesmos chamados em cada rodada e a ordem "
    "girando a cada rodada; 20 chamados de aquecimento global e 5 por rodada; 2 threads e 2 CPUs. req/s = "
    "1000/p50, uma réplica atendendo um chamado por vez. Todas as amostras em artefatos/amostras.csv."))
p = depois(p16, "  ".join(
    f"{NOMES[k].split(' (')[0]}: {f(LM[k]['p50'])} ms;" for k in VAR).rstrip(";") + ".",
    "Só o modelo (p50, vetor de features pronto, mesmo protocolo):")
cumpre = [NOMES[k] for k, c in C.items() if c["cumpre"]]
depois(p, (
    "contra os cinco alvos (p95 ≤ 4 ms, ≥ 400 req/s, ≤ 30 MB, queda ≤ 1 p.p. no limite superior do IC, "
    f"≤ US$ 150/mês), só {', '.join(cumpre)} cumpre todos. ONNX int8 falha só no throughput "
    f"({C['onnx_int8']['throughput_req_s']:.0f} req/s); destilado h=512 + ONNX int8 falha só na qualidade. "
    f"Com o modelo a {f(LM[ESC]['p50'])} ms, o pré-processamento passa a ser quase todo o tempo fim a fim: "
    "o próximo ganho não está mais no modelo."), "Contrato:")

# ---------------------------------------------------------------- 5. qualidade
def veredito(k):
    return Q[k]["conclusao"]


preencher(T[7], [[NOMES[k], f(Q["fp32"]["f1"], 4), f(Q[k]["f1"], 4),
                  f"{f(Q[k]['queda_pp'], sinal=True)} [{f(Q[k]['ic_inf_pp'], sinal=True)}; "
                  f"{f(Q[k]['ic_sup_pp'], sinal=True)}]",
                  pmc(Q[k]["mcnemar"]["p_valor"]), str(Q[k]["alteradas"]), veredito(k)]
                 for k in VAR if k != "fp32"])
p18 = texto_vazio(P[18], (
    "Queda = F1 da referência − F1 da variante, em p.p. (positivo = piorou), IC de 95% por bootstrap pareado "
    "com 2.000 reamostras sobre os 4.000 chamados de verificação; orçamento 1,0 p.p. DENTRO: o limite "
    "superior do IC cabe no orçamento; FORA: até o limite inferior passa dele. Alteradas: chamados em que a "
    "predição difere da referência fp32. Predições de cada variante em artefatos/predicoes_<variante>.csv."))
depois(p18, (
    "as variantes que só mudam a precisão (int8, PyTorch ou ORT) não têm queda distinguível de zero "
    "(McNemar p de 0,69 e 1,00; 8 predições alteradas em cada). As destiladas têm queda real (McNemar p < 0,05): "
    "h=1024 cabe no orçamento com folga de ~0,2 a 0,3 p.p.; h=512 está FORA com 95% de confiança, com ou sem "
    "int8. O int8 por cima da destilação não piorou a qualidade do aluno."), "Leitura:")

fr, fe, fo = Q["fp32"]["f1_por_classe"], Q[ESC]["f1_por_classe"], Q["destilado_h512_onnx_int8"]["f1_por_classe"]
t8 = T[8]
for _ in range(2):
    t8.add_column(t8.columns[-1].width)
cel(t8.rows[0].cells[2], "F1 escolhida (destilado h=1024 + ONNX int8)", True)
cel(t8.rows[0].cells[3], "Δ (p.p.)", True)
cel(t8.rows[0].cells[4], "F1 destilado h=512 + ONNX int8 (FORA) e Δ", True)
cabe_na_pagina(t8, [1, 1.3, 2, 1.2, 2.2])
for i in range(4):
    cel(t8.rows[i + 1].cells[1], f(fr[i], 4))
    cel(t8.rows[i + 1].cells[2], f(fe[i], 4))
    cel(t8.rows[i + 1].cells[3], f((fe[i] - fr[i]) * 100, sinal=True))
    cel(t8.rows[i + 1].cells[4], f"{f(fo[i], 4)} ({f((fo[i] - fr[i]) * 100, sinal=True)})")
texto_vazio(P[20], (
    "A queda da variante escolhida não é uniforme: P1 (crítico), a classe que o cliente mais teme errar, "
    f"fica praticamente igual ({f((fe[0] - fr[0]) * 100, sinal=True)} p.p.); a perda está em P2 "
    f"({f((fe[1] - fr[1]) * 100, sinal=True)} p.p.) e em P4. Não calculamos IC por classe (cerca de 1.000 chamados em cada), então as "
    "diferenças por classe são indicativas, não conclusivas. Na h=512 a perda em P2 e P4 chega a ~2,3 p.p."))

# ---------------------------------------------------------------- 6. hipótese da IA
rotulo(P[22], (
    "05/12/2026, Claude Code com Claude Opus 5.5 (claude-opus-5-5). Prompt e resposta registrados em "
    "hipotese_ia.md antes da coleta e não editados depois. Ressalva: o mesmo assistente escreveu o script "
    "de medição."))
rotulo(P[23], (
    "\"O serviço Tartaruga classifica chamados de suporte em P1..P4. O modelo é um MLP em PyTorch 4096 → "
    "2560 → 2560 → 2560 → 4 (23,6 M parâmetros, 94 MB em fp32), servido com lote 1 em CPU. O cliente exige "
    "rodar on-premise numa máquina de 2 vCPU, 4 GB de RAM e sem GPU, com o artefato do modelo em no máximo "
    "30 MB e queda de macro-F1 de no máximo 1 p.p. (IC de 95%, 4.000 chamados). No diagnóstico, o modelo era "
    "33,5% do tempo fim a fim (4,5 ms de 13,5 ms); o pré-processamento já tem versão otimizada. A CPU de "
    "teste é um Intel i5-10400F (AVX2, sem AVX-512 nem VNNI). Que otimização do modelo você sugere, e quanto "
    "espera ganhar em latência, tamanho e qualidade?\""))
rotulo(P[24], (
    "\"Com lote 1, cada inferência precisa ler os 94 MB de pesos e faz pouca conta sobre cada byte: o modelo "
    "é limitado por memória. Sugiro quantização dinâmica int8 das camadas nn.Linear (quantize_dynamic): o "
    "artefato cai cerca de 4x, para ~24 MB; a parte do modelo deve ficar pelo menos 2,5x mais rápida; o "
    "limite superior do IC de 95% da queda de macro-F1 deve ficar abaixo de 0,5 p.p. Se puder trocar o motor, "
    "o mesmo int8 no ONNX Runtime deve ser pelo menos 1,3x mais rápido que o int8 do PyTorch. Evitaria "
    "fp16/bf16 nesta CPU. Destilação daria mais velocidade, mas arrisca o orçamento de qualidade.\""))
H = R["hipotese_ia"]
preencher(T[9], [
    ["int8 dinâmico (PyTorch) reduz o artefato para ~24 MB", "22 a 26 MB",
     f"{f(H['1_artefato_int8_mb']['medido'])} MB", "CONFIRMADA"],
    ["int8 dinâmico acelera o modelo", "p50 só do modelo ≥ 2,5x menor",
     f"{f(LM['fp32']['p50'])} → {f(LM['int8_torch']['p50'])} ms: {f(H['2_ganho_modelo_int8_x']['medido'])}x",
     "REFUTADA"],
    ["int8 dinâmico cabe no orçamento com folga", "limite sup. do IC < 0,5 p.p.",
     f"{f(H['3_ic_sup_queda_int8_pp']['medido'])} p.p.", "CONFIRMADA"],
    ["ONNX Runtime int8 é mais rápido que PyTorch int8", "p50 só do modelo ≥ 1,3x menor",
     f"{f(LM['int8_torch']['p50'])} → {f(LM['onnx_int8']['p50'])} ms: {f(H['4_ort_int8_vs_torch_int8_x']['medido'])}x",
     "CONFIRMADA"],
])
rotulo(P[26], (
    "o diagnóstico da IA é compatível com o que medimos (int8 cortou 4x os bytes sem custo de qualidade "
    "mensurável), mas a sugestão principal, do jeito que foi dada, não funcionou: o int8 do PyTorch acelerou o "
    f"modelo só {f(H['2_ganho_modelo_int8_x']['medido'])}x, longe dos 2,5x previstos, e o serviço fim a fim "
    f"ficou com p95 de {f(LF['int8_torch']['p95'])} ms, ainda fora do contrato. Nesta build o PyTorch só tem o "
    "motor quantizado oneDNN, que em lote 1 e AVX2 ganha pouco. O ganho apareceu ao trocar o motor: o mesmo "
    f"int8 no ONNX Runtime foi {f(LM['fp32']['p50'] / LM['onnx_int8']['p50'], 1)}x mais rápido que o fp32 — a "
    "previsão 4 acertou com folga, e foi ela que salvou a hipótese. A IA também descartou a destilação por "
    "risco de qualidade; a medição mostrou que o risco era real para h=512, mas não para h=1024, que acabou "
    "sendo a única variante a cumprir o contrato inteiro."))

# ---------------------------------------------------------------- 7. decisão
rotulo(P[28], (
    "destilado h=1024 + ONNX int8 (artefatos/modelos/destilado_h1024_int8.onnx, "
    f"{f(VAR[ESC]['disco_mb'])} MB), servido no ONNX Runtime com 2 threads."))
rotulo(P[29], (
    f"latência p95 fim a fim de {f(e['p95_ms'])} ms ({f(ref['p95'] / e['p95_ms'], 1)}x menor que o fp32 e "
    f"{f(bl['p95'] / e['p95_ms'], 1)}x menor que o baseline do Trabalho 01, ambos medidos aqui), "
    f"{e['throughput_req_s']:.0f} req/s por réplica, 1 réplica no pico (US$ {e['custo_mensal_usd']:.0f}/mês), "
    f"+{MEM[ESC]['delta_mb']:.0f} MB de memória. Qualidade DENTRO do orçamento (queda {f(q['queda_pp'])} p.p., "
    f"IC até {f(q['ic_sup_pp'])} p.p.). Riscos: (1) a folga é de só {f(1 - q['ic_sup_pp'])} p.p.: a queda é "
    "real e qualquer degradação extra (outra semente, dados reais diferentes dos sintéticos) pode estourar; "
    "(2) a perda se concentra em P2; (3) é um modelo novo, que precisa de pipeline de destilação: a cada "
    "retreino do modelo original, destilar e verificar de novo. Plano B sem risco de qualidade: ONNX int8 do "
    f"modelo original, que perde só no throughput ({C['onnx_int8']['throughput_req_s']:.0f} req/s por réplica). "
    "Em nuvem, 2 réplicas cabem no custo; on-premise, uma segunda réplica na mesma máquina de 2 vCPU disputaria "
    "os mesmos núcleos, então o plano B exige uma segunda máquina ou aceitar menos de 400 req/s no pico. Se o cliente "
    "quiser a variante mais rápida e menor (destilado h=512 + ONNX int8: p95 "
    f"{f(C['destilado_h512_onnx_int8']['p95_ms'])} ms, {f(VAR['destilado_h512_onnx_int8']['disco_mb'])} MB), "
    f"teria de aceitar queda de macro-F1 de até {f(Q['destilado_h512_onnx_int8']['ic_sup_pp'])} p.p. (IC de "
    "95%), com P2 e P4 perdendo ~2,3 p.p. cada; o ganho de latência sobre a escolhida é pequeno e não paga "
    "esse custo."))
p30 = rotulo(P[30], (
    "(1) desempenho na máquina do cliente: simulamos 2 vCPU com afinidade e threads, mas CPU, cache, memória "
    "e sistema são outros; os 4 GB de RAM não foram impostos (só medimos o pico, < 0,5 GB). (2) throughput "
    "sob carga: req/s = 1000/p50 é capacidade serial, sem concorrência nem fila — isso fica para o Trabalho "
    "03. (3) qualidade em produção: os dados são sintéticos; o IC vale para esta distribuição. (4) "
    "estabilidade da destilação: um único treino (semente 42); a variação entre sementes não foi medida. (5) "
    "p99: com n = 100 por variante, o p99 é praticamente a segunda maior amostra; não o usamos para decidir."))
ult = depois(P[30], (
    "pip install -r requirements.txt; python roda_trabalho02.py (n = 100, 5 rodadas, 2 threads, CPUs 2 e 3; "
    "~50 s, com 16 s de destilação na primeira vez). Usa artefatos/modelo.pt do Trabalho 01. Saídas em "
    "artefatos/: ficha_ambiente.txt, amostras.csv, predicoes_<variante>.csv, resultados.json, log_coleta.txt e "
    "os modelos em artefatos/modelos/. A hipótese da IA está em hipotese_ia.md."), "Como reproduzir:")

d.save(BASE + "/Relatório 02 - Intervenções no modelo.docx")
print("ok")
