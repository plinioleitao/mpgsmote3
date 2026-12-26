# Alterações implementadas e cuidados de validade

## Representações semânticas e seleção de atributos
O arquivo `dados/metadados.csv` classifica cada atributo como `ordinal` ou `nominal`.
- MPG-SMOTE/SMOTE recebem somente os atributos ordinais. Eles são padronizados por fold para geometria e classificadores sensíveis à escala.
- MPG-SMOTEN/SMOTEN recebem somente os atributos nominais. K-Modes e KNN usam códigos categóricos sem interpretá-los como magnitudes; os demais classificadores recebem One-Hot Encoding.
- MPG-SMOTENC/SMOTENC recebem todos os atributos. Ordinais são tratados como colunas numéricas ordenadas e nominais como colunas categóricas. A geração/interpolação ordinal é arredondada para níveis inteiros; os valores nominais são selecionados entre categorias observadas.

## Reamostragem e vazamento
A separação externa em folds ocorre antes de qualquer ajuste de scaler ou reamostragem. SMOTE, SMOTEN e MPG recebem exclusivamente o treinamento do fold. O teste conserva a distribuição natural e não participa de imputação, padronização, codificação aprendida ou geração sintética.

## Classificadores
A lista foi reduzida a LR, SGD, KNN, LinearSVC, DT, RF, ET, XGB e CAT. O CAT recebe One-Hot Encoding nesta implementação; portanto, os resultados não devem ser descritos como avaliação de tratamento categórico nativo do CatBoost.

## Métricas
Sete métricas usam a classe prevista: Recall, Precision, F1, Specificity, Accuracy, Balanced Accuracy e MCC. ROC AUC e Average Precision usam escores contínuos orientados à classe positiva 1, obtidos por `predict_proba` quando disponível e, caso contrário, `decision_function`.

## Limitações que exigem auditoria antes do estudo definitivo
1. Confirmar a semântica dos valores `Unknown`, `Blank(s)` e ausentes no codebook SEER; a regra do alvo não deve converter automaticamente categorias desconhecidas em negativos.
2. Confirmar a adequação substantiva da interpretação ordinal de cada feature e a codificação categórica usada no cenário nominal.
3. Testar a execução de K-Modes/MPG-SMOTEN no ambiente de produção com a versão instalada de `kmodes`.
4. A distância de Hamming nominal pressupõe atributos categóricos codificados em colunas; não representa similaridade semântica entre categorias.
5. A implementação MPG preserva a lógica recebida, mas precisa ser comparada passo a passo com a especificação/artigo original antes de afirmar equivalência integral.
6. As três configurações de parâmetros alteram vários parâmetros simultaneamente; não permitem atribuir diferenças de resultado a um único parâmetro.
7. Reportar média e desvio-padrão entre folds, além da prevalência da classe positiva no teste. AP (Average Precision) não é idêntica à área trapezoidal convencional da curva Precision-Recall.
8. `class_weight="balanced"` é aplicado em LR, SGD, LinearSVC, DT, RF e ET; documentar essa diferença no desenho experimental.

## Verificações executadas nesta entrega
- `python -m compileall -q .`: concluído sem erros.
- `pytest -q`: 13 testes aprovados na revisão mais recente.
- Teste funcional de ajuste, previsão e extração de escore para os nove classificadores em ambos os cenários: aprovado no ambiente de construção.
- Execução reduzida de integração para Original/SMOTE no ordinal e Original/SMOTEN no nominal: aprovada.
- Teste do MPG ordinal com scaler: aprovado; o scaler foi usado para geometria e a função de geração retornou valores na escala original.
- Limitação: `kmodes` não estava instalado e o ambiente não tinha acesso à rede para instalá-lo. A etapa efetiva K-Modes/MPG-SMOTEN permanece pendente de teste no ambiente do usuário.
- A base SEER completa não foi executada nesta validação.
- Nesta revisão, `dados/seer.csv` foi incorporado ao projeto. O carregamento local resultou em 48.603 registros após a regra de exclusão de ausências no alvo e 12 atributos. Os metadados classificam 5 atributos como ordinais e 7 como nominais.
- A classificação ordinal dos códigos SEER deve ser auditada contra o dicionário correspondente à extração. Códigos de desconhecido/não aplicável não podem ser tratados como extremos de uma escala ordinal.

## Otimizações computacionais da reamostragem (revisão)

Foram implementadas duas otimizações sem alteração intencional dos parâmetros ou
critérios metodológicos:

1. **Reutilização da reamostragem:** em cada combinação de estratégia e fold, o
   pré-processamento e a chamada de `apply_strategy` são executados uma única vez.
   Os classificadores daquele experimento recebem exatamente os mesmos `X_res`
   e `y_res`. As partições da validação cruzada são materializadas uma vez e
   reutilizadas por todas as estratégias.
2. **Pré-computação dos vizinhos:** depois do ajuste de `NearestNeighbors` sobre
   o pool, os vizinhos de todos os elementos são consultados em lote. O laço de
   geração recupera a lista correspondente à semente sorteada, removendo o próprio
   índice como na implementação anterior. A métrica, o número de vizinhos, a
   distribuição de seleção das sementes e os critérios de aceitação permanecem
   inalterados.

Os testes automatizados verificam que a lista pré-computada coincide com a lista
obtida por consulta individual em um conjunto de teste sem empates ambíguos e que
a reamostragem é chamada uma vez por estratégia/fold, independentemente do número
de classificadores.

**Nota de validade:** a pré-computação em lote pode resolver empates de distância
na mesma ordem ou em ordem diferente da consulta individual, dependendo da versão
do scikit-learn e da estrutura dos dados. Portanto, para uma auditoria estrita de
reprodutibilidade, recomenda-se comparar os vizinhos e os exemplos sintéticos em
amostras reais representativas, com sementes fixas, antes de considerar os
resultados numéricos históricos diretamente intercambiáveis. A mudança de ordem
em empates pode alterar a sequência de candidatos, embora não altere a definição
da métrica ou o conjunto de vizinhos de menor distância em condições sem empate.
