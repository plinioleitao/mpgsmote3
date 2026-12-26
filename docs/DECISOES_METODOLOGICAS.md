# Decisões metodológicas e limitações

1. O arquivo `dados/metadados.csv` define a semântica de cada atributo como `ordinal` ou `nominal`. MPG-SMOTE usa somente os ordinais; MPG-SMOTEN usa somente os nominais; MPG-SMOTENC usa todos.
2. O mapeamento numérico e os códigos especiais SEER precisam ser confrontados com o dicionário oficial da versão de dados antes da interpretação científica.
3. No MPG-SMOTENC, atributos ordinais são tratados como numéricos ordenados para a geometria e interpolação, com arredondamento para níveis inteiros; atributos nominais usam One-Hot na geometria e seleção entre as categorias das sementes.
4. O MPG ordinal usa K-Means/Euclidiana e arredonda a interpolação sintética ao inteiro mais próximo. Esse arredondamento é uma variante operacional que deve ser relatada.
5. O MPG nominal usa K-Modes e distância de Hamming, sem interpretar os códigos como magnitudes.
6. O pool é formado por exemplos verdes e por uma fração `alpha` dos amarelos; vermelhos são excluídos.
7. A filtragem `Sobreposicao=0` compara candidatos com observações originais do conjunto de treino. A implementação não faz deduplicação global entre os sintéticos já aceitos.
8. A reamostragem ocorre dentro de cada fold de treino. O fold de teste nunca participa da geração sintética.
9. Classificadores recebem previsões de `predict()`; não há ajuste de limiar, `predict_proba` ou `decision_function`.
10. A codificação One-Hot nominal é ajustada dentro do pipeline de cada fold. KNN nominal usa distância de Hamming nos códigos originais.
11. O código é uma base experimental reproduzível, não uma validação científica dos valores de parâmetros. Faça piloto, testes e auditoria dos resultados antes de executar a campanha completa.
