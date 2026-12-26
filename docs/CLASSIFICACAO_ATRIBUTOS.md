# Classificação semântica dos atributos SEER

A classificação abaixo foi registrada em `dados/metadados.csv`. Os tipos são **nominal** e **ordinal**; não são inferidos automaticamente a partir do fato de os valores estarem armazenados como inteiros.

| Atributo | Tipo | Valores distintos observados |
|---|---|---:|
| Age recode with <1 year olds | ordinal | 16 |
| Sex | nominal | 2 |
| Race recode (White, Black, Other) | nominal | 3 |
| Histologic Type ICD-O-3 | nominal | 6 |
| Grade Recode (thru 2017) | ordinal | 4 |
| Primary Site | nominal | 11 |
| Derived AJCC T, 7th ed (2010-2015) | ordinal | 8 |
| Derived AJCC N, 7th ed (2010-2015) | ordinal | 6 |
| CS tumor size (2004-2015) | ordinal* | 12 |
| CEA Pretreatment Interpretation Recode (2010+) | nominal | 4 |
| Tumor Deposits Recode (2010+) | nominal | 2 |
| Marital status at diagnosis | nominal | 6 |

## Fundamentação e ressalvas

- **Age recode:** faixas etárias têm ordenação natural.
- **Grade:** os graus de diferenciação tumoral são ordenáveis. Códigos desconhecidos ou especiais, se presentes, não devem ser interpretados como grau mais alto/baixo.
- **AJCC T e N:** categorias de estadiamento têm ordenação clínica. Códigos de desconhecido/não aplicável devem ser tratados separadamente, não como extremos da escala.
- **CS tumor size:** marcado como ordinal porque representa tamanho tumoral/categorias relacionadas ao tamanho. *A classificação operacional requer confirmar a codificação da extração.* A documentação SEER do campo original descreve medidas em milímetros e códigos especiais para foco microscópico, códigos específicos do sítio, desconhecido e não aplicável. Portanto, não se deve assumir que todos os códigos são pontos de uma escala contínua ou ordinal simples.
- **CEA:** foi marcado como nominal porque a recodificação contém estados clínicos (normal, elevado, borderline) e estados especiais, e não se deve converter os códigos inteiros diretamente em magnitudes. A documentação SEER identifica explicitamente as categorias normal, elevado, borderline e códigos especiais.
- **Tumor Deposits:** variável binária de presença/ausência, sem gradação ordinal adotada neste estudo.
- **Sex, Race, Histologic Type, Primary Site e Marital status:** categorias sem ordem natural para a finalidade desta modelagem.

## Uso pelo software

- `mpg-smote`: seleciona exclusivamente os cinco atributos ordinais.
- `mpg-smoten`: seleciona exclusivamente os sete atributos nominais.
- `mpg-smotenc`: utiliza os doze atributos; os ordinais entram como variáveis numéricas ordenadas e os nominais como categóricos.
- No SMOTENC e MPG-SMOTENC, os valores ordinais sintéticos são arredondados para níveis inteiros. Isso preserva a codificação discreta, mas não resolve automaticamente códigos especiais: esses códigos precisam ser mapeados/mascarados ou tratados como categoria especial conforme o dicionário da extração.

A classificação é uma decisão metodológica explícita e deve ser revisada contra o dicionário/codebook correspondente à versão e ao processo de extração da base SEER antes da análise definitiva.
