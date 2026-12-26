# Experimentos MPG — três representações

## Preparação
Instale `pip install -r requirements.txt` no ambiente virtual existente. A base `seer.csv` já está incluída em `dados/`, juntamente com `metadados.csv`. A execução sem arquivo local conserva o fallback de URL do projeto anterior; para garantir o uso da base local, confira o caminho.

## Configuração
As três configurações estão em `parametros/`, sem subdiretórios por cenário. Em cada arquivo, selecione `versoes_mpg`: `['mpg-smote']`, `['mpg-smoten']`, `['mpg-smotenc']` ou qualquer combinação sem repetição. A seleção determina os cenários executados e suas estratégias. As listas ficam diretamente em `listas/`.

- `ordinal`: usa somente os atributos marcados como ordinais; MPG-SMOTE, SMOTE, Original e ROS-100%.
- `nominal`: usa somente os atributos marcados como nominais; MPG-SMOTEN, SMOTEN, Original e ROS-100%.
- `misto`: usa todos os atributos, combinando ordinais e nominais; MPG-SMOTENC, SMOTENC, Original e ROS-100%.

SMOTE, SMOTEN e SMOTENC são os respectivos controles convencionais. ROS-100% duplica **cada** registro minoritário uma vez (não sorteia com reposição); não gera dados sintéticos nem iguala necessariamente as classes.

## Base e metadados
`dados/seer.csv` contém a base original fornecida pelo pesquisador. `dados/metadados.csv` registra `atributo,tipo`, usando exclusivamente `ordinal` ou `nominal`.

A versão `mpg-smote` utiliza somente os atributos ordinais; `mpg-smoten` utiliza somente os nominais; `mpg-smotenc` utiliza todos os atributos, tratando ordinais como variáveis numéricas ordenadas e nominais como categóricas. No SMOTENC, os atributos ordinais são passados como numéricos e arredondados para níveis inteiros válidos após a geração. No MPG-SMOTENC, a interpolação ordinal também é arredondada; atributos nominais são escolhidos entre os valores das sementes.

A classificação fornecida é uma proposta semântica baseada nos nomes e nos valores observados. Códigos especiais (desconhecido, não aplicável, não documentado) precisam ser tratados como categorias especiais, e não como extremos da escala ordinal. Em particular, verifique a codificação de Grade, AJCC T/N, CS tumor size e CEA no dicionário da versão SEER utilizada antes de interpretar resultados científicos. O tamanho do tumor tem códigos especiais e não deve ser interpretado como uma escala ordinal simples sem esse tratamento.

## Execução
```
python run_MPG.py listas/experimentos_piloto.txt --dados dados/seer.csv --metadados dados/metadados.csv
python run_MPG.py listas/experimentos.txt --dados dados/seer.csv
```
`--somente ordinal|nominal|misto` restringe a execução; `todos` é o padrão (`ambos` é alias). O arquivo de metadados só é necessário quando o cenário misto é executado. A pasta de cada execução recebe cópia da configuração, metadados quando aplicáveis, manifesto, log e CSVs por fold e resumidos.

## Definição operacional do MPG-SMOTENC
Esta é uma extensão proposta, não uma equivalência automática ao MPG-SMOTEN. No treino de cada fold, o agrupamento da classe majoritária usa K-Means em uma representação concatenada: numéricos padronizados e categorias One-Hot. A distância dos vizinhos é euclidiana nessa representação. Os perfis de aceitação usam frequências de categorias e, para numéricos, frequências de intervalos definidos pelos quantis 20/40/60/80 da classe majoritária (limites repetidos são removidos). Os valores numéricos são interpolados; para cada atributo categórico, escolhe-se o valor de uma das duas sementes. O critério de aceitação e os parâmetros MPG são os mesmos das outras versões, mas a geometria e a discretização são escolhas metodológicas adicionais. Avalie sua sensibilidade. A ponderação relativa de categorias e numéricos não foi otimizada.

Nos modelos mistos, numéricos são padronizados e categorias recebem One-Hot, com ajuste no treino; KNN usa distância euclidiana nessa representação. O pré-processamento do classificador é ajustado no treino reamostrado, sem usar o teste. No cenário ordinal, a padronização original é ajustada no treino antes da reamostragem. As comparações entre cenários incluem diferenças de representação, não apenas do algoritmo de reamostragem.

## Validação
Validação estratificada de 10 folds, sementes fixas, reamostragem apenas no treino, reutilizada entre classificadores. Os parâmetros MPG das três configurações foram preservados. `python -m pytest -q` executa testes automatizados. Os testes pequenos não substituem uma execução completa no SEER. Revise códigos de valores desconhecidos no alvo antes de publicar; o tratamento de alvo foi mantido do projeto anterior.
