# 💳 Previsão de inadimplência em cartões de crédito

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Idioma](https://img.shields.io/badge/idioma-portugu%C3%AAs--BR-009739)
![Dados](https://img.shields.io/badge/dados-UCI-315C8C)
![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-2E7D32)

> Projeto de ciência de dados para estimar o risco de inadimplência no próximo mês e comparar políticas de decisão considerando o custo diferente de cada tipo de erro.

![Visão geral do fluxo de análise](images/visao_geral.svg)

## Sumário

- [Objetivo](#objetivo)
- [Dados](#dados)
- [Como a análise funciona](#como-a-análise-funciona)
- [Cenário de custos](#cenário-de-custos)
- [Resultados e gráficos](#resultados-e-gráficos)
- [Principais conclusões](#principais-conclusões)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Como executar](#como-executar)
- [Arquivos gerados](#arquivos-gerados)
- [Limitações e uso responsável](#limitações-e-uso-responsável)
- [Licença](#licença)

## Objetivo

Emissores de cartão precisam estimar o risco de atraso para planejar a revisão de crédito, o contato preventivo e a priorização de casos. Este projeto constrói um fluxo reproduzível que parte da base histórica, compara modelos e mostra como o limiar de classificação muda o equilíbrio entre clientes sinalizados e inadimplências não identificadas.

O resultado é uma **ferramenta de análise**, não uma decisão automática de crédito. O modelo deve ser validado na população e no contexto em que será usado.

## Dados

A análise usa a base pública [Default of Credit Card Clients, da UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), com registros de 30 mil clientes de cartão de crédito de Taiwan, de abril a setembro de 2005.

A variável alvo indica se houve inadimplência no mês seguinte. As colunas originais da UCI mantêm seus nomes técnicos:

| Grupo | Exemplos de variáveis |
|---|---|
| Limite de crédito | <code>LIMIT_BAL</code> |
| Perfil demográfico | <code>SEX</code>, <code>EDUCATION</code>, <code>MARRIAGE</code>, <code>AGE</code> |
| Histórico de pagamentos | <code>PAY_1</code> a <code>PAY_6</code> |
| Valores das faturas | <code>BILL_AMT1</code> a <code>BILL_AMT6</code> |
| Valores pagos | <code>PAY_AMT1</code> a <code>PAY_AMT6</code> |
| Alvo | <code>DEFAULT</code> — inadimplência no mês seguinte |

O carregador baixa a base quando necessário, remove o identificador, harmoniza categorias sem documentação e elimina perfis duplicados. O conjunto é separado de forma estratificada em treino e teste.

## Como a análise funciona

1. **Prepara os dados:** corrige nomes de colunas, trata categorias e cria variáveis derivadas do histórico de cada cliente.
2. **Compara modelos:** regressão logística, floresta aleatória e XGBoost são avaliados com validação cruzada estratificada em cinco partições.
3. **Escolhe limiares no treino:** usa probabilidades fora da amostra (*out-of-fold*) para encontrar um limiar que maximiza F1 e outro que minimiza o custo hipotético.
4. **Avalia uma vez no teste:** calcula as métricas finais sem usar o teste para escolher o modelo ou os limiares.
5. **Gera evidências:** salva tabelas, gráficos de desempenho e explicações SHAP.

As variáveis derivadas são calculadas cliente a cliente. A normalização fica dentro dos *pipelines* do scikit-learn e é ajustada somente nas partições de treinamento.

## Cenário de custos

Os valores abaixo são **hipóteses ilustrativas configuradas no projeto**, não estimativas observadas de um banco:

![Custos ilustrativos de falsos negativos e falsos positivos](images/matriz_de_custos.svg)

O limiar orientado a custo é escolhido nas previsões fora da amostra do treino. O gráfico mostra como essa política se comporta no teste; ele não escolhe uma política com base nos resultados do teste.

## Resultados e gráficos

As oito figuras abaixo mostram os resultados da análise de referência, com os rótulos em português. O código que as gera está em [src/evaluate.py](src/evaluate.py); execute o fluxo descrito em [Como executar](#como-executar) para recriar os gráficos a partir dos dados e dos modelos.

### Distribuição da inadimplência

![Distribuição da inadimplência no conjunto de dados: 23.335 clientes sem inadimplência e 6.630 com inadimplência](images/01_target_distribution.png)

### Curvas ROC

![Curvas ROC no conjunto de teste para regressão logística, floresta aleatória e XGBoost](images/04_roc_curves.png)

### Matriz de confusão do melhor modelo

![Matriz de confusão da floresta aleatória, com limiar 0,28](images/05_confusion_matrix.png)

### Curva de precisão e sensibilidade

![Curva de precisão e sensibilidade da floresta aleatória no conjunto de teste](images/06_precision_recall_curve.png)

### Análise do limiar

![Precisão, sensibilidade e F1 em diferentes limiares de decisão](images/09_threshold_analysis.png)

### Custo esperado por limiar

![Custo esperado no conjunto de teste para cada limiar, com destaque para o menor custo observado](images/10_business_cost.png)

O menor custo mostrado é uma observação descritiva do conjunto de teste. A política de custo continua sendo escolhida apenas com previsões fora da amostra do treino.

### Comparação de políticas de decisão

![Comparação entre o corte padrão, o limiar ótimo para F1 e o limiar ótimo para custo](images/11_policy_comparison.png)

### Explicabilidade SHAP

![Resumo SHAP das variáveis com maior impacto na previsão de inadimplência](images/08_shap_summary.png)

A avaliação também gera distribuição por idade, mapa de correlação, importância das variáveis e análise de custo. As métricas completas ficam em <code>reports/metrics.json</code>.

## Principais conclusões

Os pontos abaixo resumem os resultados de referência apresentados nas figuras e na comparação de políticas:

- **O histórico recente de pagamentos tem maior peso:** <code>PAY_1</code> (situação em setembro) e a variável derivada <code>PAY_TREND</code> são as duas variáveis mais importantes para a floresta aleatória, com 24,9% e 15,9% da importância total.
- **Um ou dois meses de atraso elevam o risco:** a taxa de inadimplência fica perto de 13% entre clientes sem atraso (<code>PAY_1 ≤ 0</code>), 34% com um mês de atraso e 69% com dois meses.
- **Modelos de árvore superam a referência linear:** a AUC ROC média na validação cruzada é 0,785, contra 0,724 da regressão logística, o que aponta para relações não lineares nos dados.
- **O corte padrão deixa passar muitos casos:** com limiar 0,50, a sensibilidade é de cerca de 36%. O limiar que maximiza F1, 0,28, eleva a sensibilidade para 55% e reduz o custo estimado em 27% (de R$ 4,29 milhões para R$ 3,13 milhões).
- **Custos assimétricos favorecem maior sensibilidade:** com custo de falso negativo 25 vezes maior que o de falso positivo, o limiar 0,10 identifica cerca de 90% das inadimplências e reduz o custo estimado em 71% frente ao corte padrão.

## Estrutura do projeto

~~~text
inadimplencia-cartao/
├── data/raw/                       # Base baixada; ignorada pelo Git
├── images/
│   ├── visao_geral.svg             # Diagrama do fluxo
│   ├── matriz_de_custos.svg        # Diagrama de custos ilustrativos
│   └── *.png                       # Gráficos gerados pela avaliação
├── models/                         # Modelos treinados; ignorados pelo Git
├── notebooks/
│   └── analise_inadimplencia.ipynb # Notebook em português
├── reports/
│   ├── ficha_do_modelo.md
│   └── metrics.json                # Gerado localmente
├── src/
│   ├── __init__.py
│   ├── data_processing.py
│   ├── train.py
│   └── evaluate.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
~~~

## Como executar

Requer Python 3.10 ou superior. Na raiz do repositório:

~~~bash
git clone https://github.com/DavyDaSilva/inadimpl-ncia_de_cart-o_de_cr-dito.git
cd inadimpl-ncia_de_cart-o_de_cr-dito
python -m venv .venv
~~~

Ative o ambiente virtual e instale as dependências.

**Windows PowerShell**
~~~powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

**macOS ou Linux**
~~~bash
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

Treine e avalie:

~~~bash
python -m src.train
python -m src.evaluate
~~~

A primeira execução precisa de internet para baixar a base da UCI. Para abrir o notebook, inicie <code>jupyter lab</code> na raiz.

## Arquivos gerados

- <code>data/raw/</code>: cópia local da base.
- <code>models/</code>: pipelines treinados e limiares escolhidos.
- <code>reports/metrics.json</code>: métricas de validação cruzada e teste.
- <code>images/*.png</code>: gráficos da análise e da explicabilidade.

Esses artefatos são gerados localmente e ignorados pelo Git para evitar publicar dados, modelos binários ou resultados desatualizados.

## Limitações e uso responsável

- A base representa clientes de Taiwan em 2005. Ela não representa automaticamente clientes atuais ou o mercado brasileiro.
- Os custos de R$ 5.000 e R$ 200 são parâmetros de cenário e precisam ser substituídos por estimativas justificadas.
- Atributos demográficos exigem análise de equidade, necessidade e conformidade jurídica.
- Métricas agregadas não substituem validação operacional, análise de calibração e monitoramento.
- A saída deve apoiar análise humana. Não use o modelo sozinho para aprovar, negar ou limitar crédito.

## Licença

Distribuído sob a licença MIT. Consulte [LICENSE](LICENSE).
