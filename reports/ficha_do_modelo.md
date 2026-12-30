# Ficha do modelo

## Finalidade

Estimar a probabilidade de inadimplência no próximo mês com o histórico de pagamentos, faturas e características dos clientes da base UCI. O projeto é demonstrativo e não deve tomar decisões de crédito sem validação independente.

## Dados e avaliação

- Fonte: [UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).
- População: 30 mil titulares de cartão de Taiwan, observados entre abril e setembro de 2005.
- Alvo: inadimplência no mês seguinte.
- Divisão: 80% treino e 20% teste, estratificada, com semente fixa.
- Modelos: regressão logística, floresta aleatória e XGBoost.
- Seleção do modelo: média da ROC-AUC em validação cruzada estratificada de cinco partições.
- Limiares F1 e de custo: previsões fora da amostra do treino.
- O conjunto de teste fica reservado à avaliação final.

O resumo reproduzível da execução fica em <code>metrics.json</code>.

## Hipóteses de custo e limitações

O código usa R$ 5.000 por falso negativo e R$ 200 por falso positivo como cenário ilustrativo. Esses parâmetros não foram estimados a partir da base e precisam de validação no contexto de negócio.

A base é histórica e geograficamente específica; não representa automaticamente clientes brasileiros ou atuais. A presença de atributos demográficos exige análise de equidade, necessidade e conformidade jurídica. As previsões devem apoiar análise humana, sem uso isolado para negar ou limitar crédito.
