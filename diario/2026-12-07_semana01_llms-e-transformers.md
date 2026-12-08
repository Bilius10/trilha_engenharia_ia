# Semana 01 · LLMs e Transformers

**Período:** 07–11 dez 2026  
**Semana:** 1 de 26  
**Mês:** 1 — Fundamentos de LLMs  
**Meta mensal:** Java LLM Gateway  
**Carga semanal:** 8 horas

---

## Visão geral da semana

| Dia | Data | Foco | Tempo | Status |
|---|---|---|---|---|
| Dia 1 | 07/12 Dom | Machine Learning essencial + intro a Transformers | 1h30 | ⬜ |
| Dia 2 | 08/12 Seg | Tokens, embeddings, context window e atenção | 1h30 | ⬜ |
| Dia 3 | 09/12 Ter | Treinamento × inferência + parâmetros de geração | 1h30 | ⬜ |
| Dia 4 | 10/12 Qua | Limitações, alucinações + exercício da semana | 2h | ⬜ |
| Dia 5 | 11/12 Qui | Projeto Java LLM Gateway + revisão e autoavaliação | 1h30 | ⬜ |

---

## Dia 1 — Machine Learning essencial + intro a Transformers
**Data:** 07/12/2026 · 1h30

### Tópicos
- [x] O que é Machine Learning e onde os LLMs se encaixam
- [x] Redes neurais: neurônios, camadas, ativação
- [x] A arquitetura Transformer: visão geral (encoder, decoder, atenção)
- [x] Por que Transformers substituíram RNNs e LSTMs

### Notas

#### O que é Machine Learning e onde os LLMs se encaixam?

Machine Learning é um subconjunto de IA em que sistemas aprendem padrões a partir de dados, sem que o programador escreva regras explícitas do domínio. Dentro do ML, o **Deep Learning** usa redes neurais profundas para representar padrões complexos.

LLMs (Large Language Models) são modelos de Deep Learning treinados em volumes massivos de texto com um objetivo simples: **prever o próximo token**. Esse treinamento é **auto-supervisionado** — o próprio texto fornece os rótulos, sem intervenção humana. A escala (bilhões de parâmetros, trilhões de tokens) é o que permite que capacidades complexas como raciocínio e geração de código emerjam desse objetivo aparentemente simples.

O resultado é **probabilístico**: o modelo não "sabe" uma resposta — ele distribui probabilidade sobre todos os tokens possíveis e escolhe com base nisso. Quem controla o quão "criativa" ou determinística é essa escolha é a **temperatura**.

#### Hierarquia

```
Inteligência Artificial
└── Machine Learning          ← aprende padrões de dados, sem regras explícitas
    └── Deep Learning         ← ML com redes neurais profundas (muitas camadas)
        └── Modelos de linguagem
            └── LLMs          ← escala massiva: bilhões de parâmetros + trilhões de tokens
```

#### Paradigmas do ML

| Paradigma | Como aprende | Exemplo |
|---|---|---|
| Supervisionado | Com rótulos humanos (entrada → saída esperada) | Classificador de spam |
| Não-supervisionado | Sem rótulos, encontra padrões sozinho | Clustering de clientes |
| Auto-supervisionado | O próprio dado gera o rótulo | LLMs (prever próximo token) |
| Por reforço | Aprende por recompensas e penalidades | RLHF no fine-tuning de LLMs |

#### Fases do treinamento de um LLM

1. **Pré-treinamento** — modelo lê trilhões de tokens e aprende a prever o próximo (auto-supervisionado)
2. **Fine-tuning / RLHF** — ajuste com feedback humano para transformar "completador de texto" em assistente útil
3. **Inferência** — o modelo usa o que aprendeu para gerar respostas, token a token

> **Ponto-chave:** LLMs não são uma *forma de treinar*, são um *tipo de modelo*. O método de treinamento deles é o aprendizado auto-supervisionado em escala.

### Redes neurais: neurônios, camadas, ativação

#### Neurônio

O neurônio é o processador dos dados recebidos. Ele recebe valores de entrada, atribui um peso a cada um, calcula a soma ponderada, adiciona um bias e repassa o resultado — após a ativação — para todos os neurônios da camada seguinte.

```
x1 ──(×w1)──┐
x2 ──(×w2)──┤──[ z = Σ(x·w) + b ]──[ ativação f(z) ]──► saída
x3 ──(×w3)──┘
```

- **x** — entradas (dados brutos ou saída da camada anterior)
- **w** — pesos: o quanto cada entrada importa. Ajustados pelo treinamento
- **b** — bias: deslocamento fixo, permite o neurônio disparar mesmo com entradas fracas
- **z** — soma ponderada: resultado antes da ativação
- **f(z)** — ativação: decide o que passa adiante

> O neurônio não é fonte de dados — é um processador. Os dados entram pela primeira camada; a partir daí cada camada recebe a saída da anterior.

#### Camadas

As camadas são **níveis de processamento**, não trechos do treinamento. O treinamento acontece na rede inteira de uma vez — as camadas definem a estrutura por onde o dado passa.

```
Camada de entrada  →  recebe os dados brutos (tokens como vetores)
Camadas ocultas    →  níveis crescentes de abstração
Camada de saída    →  produz o resultado (no LLM: probabilidades via Softmax)
```

Profundidade = número de camadas ocultas. É o "Deep" do Deep Learning. Camadas iniciais capturam padrões simples (letras, sílabas); camadas mais fundas capturam conceitos abstratos (semântica, intenção).

A profundidade é um **hiperparâmetro** — definida pelo engenheiro antes do treinamento, fica fixa durante e após ele.

#### Ativação

A função de ativação decide o valor que o neurônio envia para a próxima camada. Sem ela, empilhar camadas não adiciona capacidade — tudo colapsaria em uma única operação linear.

| Função | Comportamento | Onde é usada |
|---|---|---|
| **ReLU** | z < 0 → 0 · z ≥ 0 → z | Camadas ocultas |
| **GeLU** | Versão suavizada da ReLU | Transformers (GPT, Claude) |
| **Sigmoid** | Comprime para (0, 1) | Classificação binária |
| **Softmax** | Converte vetor de scores em probabilidades que somam 1 | Última camada dos LLMs |

> **Softmax é diferente das outras:** não age num neurônio isolado — olha todos os neurônios da camada de saída ao mesmo tempo e redistribui os valores como probabilidades. É aqui que o resultado probabilístico do LLM acontece.

---

### A arquitetura Transformer: visão geral (encoder, decoder, atenção)

#### Por que o Transformer foi criado

Redes anteriores (RNNs, LSTMs) liam texto palavra por palavra em sequência e esqueciam o início em textos longos. O Transformer resolve isso lendo **todos os tokens ao mesmo tempo** e calculando a relação entre cada par deles.

#### Mecanismo de atenção

Para cada token, a atenção pergunta: *"quais outros tokens desta sequência são relevantes para entender este?"*

Cada token recebe um score de atenção em relação a todos os outros. Tokens relevantes recebem peso alto, irrelevantes recebem peso baixo. O resultado é uma representação do token enriquecida com o contexto de toda a sequência.

```
"O banco na margem do rio transbordou"
   ↑
   "banco" → presta atenção em: "margem"(20%), "rio"(15%), "transbordou"(10%)
            ignora: "que", "fica", "na"
```

#### Encoder e Decoder

| Componente | Atenção | O que faz | Devolve |
|---|---|---|---|
| **Encoder** | Bidirecional — vê todos os tokens | Entende a entrada inteira de uma vez | Vetores de significado por token |
| **Decoder** | Causal — só vê tokens já gerados | Gera saída token a token | Próximo token (probabilidade via Softmax) |

#### O bloco interno (repete N vezes)

```
entrada
   ↓
[ Self-Attention ]    ← cada token olha para todos os outros
   ↓
[ Add & Norm ]        ← residual connection + normalização
   ↓
[ Feed-Forward ]      ← processa cada token individualmente
   ↓
[ Add & Norm ]
   ↓
saída → próximo bloco
```

#### Três tipos de modelo

| Tipo | Componente | Exemplos | Uso |
|---|---|---|---|
| Encoder-only | Só encoder | BERT, RoBERTa | Embeddings, busca semântica |
| Decoder-only | Só decoder | GPT, Claude, Llama | Geração de texto — LLMs |
| Encoder-Decoder | Os dois | T5, BART | Tradução, resumo |

> **LLMs como Claude e GPT são decoder-only.** Recebem um contexto (prompt) e geram tokens um a um, cada novo token condicionado a todos os anteriores.

#### Por que LLMs são decoder-only sem um encoder separado

Durante o pré-treinamento, trilhões de tokens passaram pelo processo de aprendizado — o modelo internalizou padrões, semântica e fatos. Esse conhecimento ficou codificado nos **pesos** da rede.

```
Pré-treinamento → pesos ajustados = "memória comprimida" de trilhões de tokens
                        ↓
            Conhecimento já está dentro do modelo
```

O modelo não precisa de um encoder separado porque **ele mesmo já é o encoder** — os pesos já contêm a representação do mundo aprendida no treino.

#### Conexão com RAG (Semana 2)

O conhecimento nos pesos tem **data de corte** e não sabe sobre documentos externos. Por isso o RAG usa dois modelos separados:

```
[Documentos] → Encoder-only → vetores → banco vetorial
                                              ↓
[Pergunta] → Encoder-only → vetor → busca similaridade → trechos relevantes
                                              ↓
             [Pergunta + trechos] → Decoder-only (LLM) → resposta
```

| Fonte de conhecimento | O que é |
|---|---|
| Conhecimento nos pesos | O que o modelo aprendeu no pré-treinamento |
| Conhecimento no contexto | O que você injeta via RAG, ferramentas ou histórico |

---

## Dia 2 — Tokens, embeddings, context window e atenção
**Data:** 08/12/2026 · 1h30

### Tópicos
- [ ] Tokenização: como texto vira números (BPE, WordPiece)
- [ ] Embeddings: representação vetorial de tokens
- [ ] Self-attention e multi-head attention
- [ ] Context window: o que cabe e o que não cabe no modelo

### Notas

<!-- Suas anotações aqui -->

### Referências do dia
- Artigo "Attention Is All You Need": https://arxiv.org/abs/1706.03762
- Visualização de atenção: https://jalammar.github.io/illustrated-transformer/

---

## Dia 3 — Treinamento × inferência + parâmetros de geração
**Data:** 09/12/2026 · 1h30

### Tópicos
- [ ] Pré-treinamento × fine-tuning × inferência
- [ ] O que acontece durante a inferência (passo a passo)
- [ ] Temperatura: como afeta criatividade e determinismo
- [ ] Top-p (nucleus sampling) e top-k
- [ ] Outros parâmetros: max_tokens, stop sequences, frequency penalty

### Notas

<!-- Suas anotações aqui -->

### Referências do dia
- Documentação de parâmetros da API Anthropic: https://docs.anthropic.com/en/api/messages
- Playground da OpenAI ou Anthropic para testar temperatura/top-p ao vivo

---

## Dia 4 — Limitações, alucinações + exercício da semana
**Data:** 10/12/2026 · 2h

### Tópicos
- [ ] Alucinações: por que acontecem e como detectar
- [ ] Knowledge cutoff e limitações de dados
- [ ] Raciocínio, matemática e tarefas que LLMs erram mais
- [ ] Estratégias para mitigar problemas (prompts, grounding, verificação)

### Exercício da semana
> Desenhar o caminho completo de uma requisição até a resposta do modelo.

#### Fluxo

```
[Texto do usuário]
      ↓
[Tokenizador]       → texto → sequência de IDs de tokens
      ↓
[Embedding Layer]   → IDs → vetores densos
      ↓
[N× Transformer Blocks]
   ├─ Self-Attention (multi-head)
   ├─ Feed-Forward Network
   └─ Layer Norm + Residual
      ↓
[Linear + Softmax]  → logits → probabilidades sobre vocabulário
      ↓
[Sampling]          → temperatura / top-p → próximo token
      ↓
[Decodificador]     → repete até <EOS> ou max_tokens
      ↓
[Destokenização]    → IDs → texto legível
      ↓
[Resposta final]
```

#### Explique cada etapa com suas palavras

1. **Tokenização** — _escreva aqui_
2. **Embedding** — _escreva aqui_
3. **Self-Attention** — _escreva aqui_
4. **Transformer Blocks** — _escreva aqui_
5. **Sampling** — _escreva aqui_
6. **Destokenização** — _escreva aqui_

### Notas

<!-- Suas anotações aqui -->

---

## Dia 5 — Projeto + revisão e autoavaliação
**Data:** 11/12/2026 · 1h30

### Projeto — Java LLM Gateway (início)
- [ ] Criar projeto Spring Boot com dependência Spring AI
- [ ] Configurar cliente para chamar um LLM (Ollama local ou API)
- [ ] Fazer uma requisição simples e retornar a resposta em texto
- [ ] Registrar no código o que ainda falta para a entrega do mês

### Dúvidas e pontos em aberto

<!-- O que ficou sem resposta durante a semana? -->

-

### Síntese da semana

<!-- 3–5 frases: o que você aprendeu de mais importante? -->

### Autoavaliação

| Critério | 0 | 1 | 2 |
|---|:---:|:---:|:---:|
| Explico o que é um LLM e onde ele se encaixa | | | |
| Descrevo a arquitetura Transformer (macro) | | | |
| Diferencio treinamento de inferência | | | |
| Explico o que são tokens e embeddings | | | |
| Entendo context window e self-attention | | | |
| Ajusto temperatura e top-p com intenção | | | |
| Reconheço limitações e risco de alucinações | | | |

> 0 = não domino · 1 = entendo com auxílio · 2 = explico autonomamente

---

_Trilha de Engenharia de IA — Semana 1/26 · 8h/semana_
