# Hipótese da IA (registrada ANTES das medições do Trabalho 02)

- **Data:** 05/12/2026
- **Ferramenta / modelo:** Claude Code, modelo Claude Opus 5.5 (`claude-opus-5-5`)
- **Observação:** o mesmo assistente escreveu o código de medição (`roda_trabalho02.py`).
  A resposta abaixo foi registrada antes de qualquer variante ser medida e não foi editada depois.

## Prompt

> O serviço Tartaruga classifica chamados de suporte em P1..P4. O modelo é um MLP em PyTorch
> 4096 → 2560 → 2560 → 2560 → 4 (23,6 M parâmetros, 94 MB em fp32), servido com lote 1 em CPU.
> O cliente exige rodar on-premise numa máquina de 2 vCPU, 4 GB de RAM e sem GPU, com o artefato do
> modelo em no máximo 30 MB e queda de macro-F1 de no máximo 1 p.p. (IC de 95%, 4.000 chamados).
> No diagnóstico, o modelo era 33,5% do tempo fim a fim (4,5 ms de 13,5 ms); o pré-processamento já
> tem versão otimizada. A CPU de teste é um Intel i5-10400F (AVX2, sem AVX-512 nem VNNI).
> Que otimização do modelo você sugere, e quanto espera ganhar em latência, tamanho e qualidade?

## Resposta (trecho relevante)

> Com lote 1, cada inferência precisa ler os 94 MB de pesos e faz pouca conta sobre cada byte: o modelo
> é limitado por memória, não por aritmética. A alavanca é reduzir os bytes de peso. Sugiro
> **quantização dinâmica int8 das camadas `nn.Linear`** (`torch.ao.quantization.quantize_dynamic`):
>
> 1. O artefato cai cerca de 4x, para ~24 MB, e passa a caber no limite de 30 MB.
> 2. A parte do modelo deve ficar **pelo menos 2,5x mais rápida** (não 4x, porque a ativação ainda é
>    quantizada em tempo de execução e há overhead fixo de chamada).
> 3. A perda de qualidade deve ser pequena: um MLP com ReLU e 4 classes tolera bem int8 por tensor.
>    Espero que o **limite superior do IC de 95% da queda de macro-F1 fique abaixo de 0,5 p.p.**
> 4. Se puder trocar o motor, o mesmo int8 no **ONNX Runtime** deve ser **pelo menos 1,3x mais
>    rápido que o int8 do PyTorch** no modelo, por ter menos overhead por chamada em lote 1.
>
> Evitaria fp16/bf16 nesta CPU: sem AVX-512 BF16/FP16 não há ganho de velocidade, só de tamanho
> (47 MB, que ainda estoura os 30 MB). Destilação para uma rede mais estreita daria mais velocidade,
> mas pede retreino e arrisca o orçamento de qualidade.

## Afirmações mensuráveis (a conferir na seção 6 do relatório)

| # | Afirmação | Previsão | Como medir |
|---|---|---|---|
| 1 | int8 dinâmico (PyTorch) reduz o artefato para ~24 MB | 22–26 MB, ≤ 30 MB | tamanho do arquivo salvo |
| 2 | int8 dinâmico acelera o modelo | p50 só do modelo ≥ 2,5x menor que fp32 | medição intercalada, só modelo, 2 threads |
| 3 | int8 dinâmico cabe no orçamento com folga | limite superior do IC 95% da queda < 0,5 p.p. | bootstrap pareado, 4.000 chamados |
| 4 | ONNX Runtime int8 é mais rápido que PyTorch int8 | p50 só do modelo ≥ 1,3x menor | medição intercalada, só modelo, 2 threads |
