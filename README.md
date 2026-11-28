# Classificação de Pneumonia em Radiografias de Tórax

Projeto Final da disciplina **Modelagem de Análise e Aquisição de Padrões em
IA**, Sistemas de Informação (8º período), Centro Universitário Salesiano
(UniSales), 2026/2. Professor: Alexandre Barbosa de Souza.

**Autor:** Marco Antonio Muniz Galter

Sistema de reconhecimento de padrões que classifica radiografias de tórax
pediátricas em **NORMAL** ou **PNEUMONIA**, comparando três paradigmas de
aprendizado de máquina:

| Paradigma | Modelo |
|---|---|
| Supervisionado (obrigatório) | Regressão Logística e SVM (kernel RBF) sobre atributos do PCA, ajustados com GridSearchCV e validação cruzada |
| Deep Learning (escolhido) | Rede neural convolucional (CNN) treinada do zero |
| Não supervisionado (bônus) | K-Means sobre atributos do PCA |

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia),
Kaggle, licença CC BY 4.0, derivado de Kermany et al. (2018, *Cell*). São
5.856 radiografias de crianças de 1 a 5 anos, de um hospital de Guangzhou
(China). O notebook baixa os dados automaticamente com `kagglehub`.

| Conjunto | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| Treino (pasta `train`) | 1.341 | 3.875 | 5.216 |
| Teste (pasta `test`) | 234 | 390 | 624 |

## Estrutura do repositório

```
.
├── projeto_final_padroes_ia.ipynb   notebook completo, executado e comentado
├── requirements.txt                 bibliotecas usadas
└── relatorio/
    ├── relatorio_final.pdf          relatório final em PDF
    ├── main.tex                     fonte LaTeX do relatório (Overleaf)
    └── figuras/                     gráficos usados no relatório
```

## Metodologia

1. **Aquisição e EDA:** contagem por classe, exemplos, tamanhos, modo de cor e
   checagem de arquivos corrompidos.
2. **Pré-processamento:** tons de cinza, redimensionamento para 64×64,
   normalização para [0, 1], padronização e **PCA** (dentro de um `Pipeline`,
   sem vazamento entre as partes da validação cruzada); **LDA** para
   visualização.
3. **Modelagem:** GridSearchCV com validação cruzada estratificada de 5 partes
   (critério: F1 macro) para os modelos supervisionados; escolha da taxa de
   aprendizado da CNN pela perda de validação; K-Means com k de 2 a 6
   (Silhouette Score e método do cotovelo).
4. **Avaliação:** acurácia, precisão, recall, F1, F1 macro, ROC AUC, matrizes
   de confusão, curvas ROC, Silhouette, ARI e análise de erros.

## Principais resultados (conjunto de teste)

| Modelo | Acurácia | Recall NORMAL | F1 macro | ROC AUC | Tempo em CPU |
|---|---|---|---|---|---|
| Sempre PNEUMONIA (referência) | 0,625 | 0,000 | 0,385 | - | - |
| Regressão Logística | 0,744 | 0,333 | 0,661 | 0,905 | 202 s |
| **SVM (RBF)** | **0,766** | **0,397** | **0,700** | 0,906 | 80 s |
| CNN | 0,728 | 0,278 | 0,627 | **0,918** | 879 s |
| K-Means (k=2) | 0,625 | 0,000 | 0,385 | - | < 1 s |

- Na validação cruzada os modelos supervisionados chegaram a **F1 macro de
  0,965** (SVM), mas no teste o melhor foi **0,700**. A queda aparece em todos
  os paradigmas e é maior na CNN, o modelo mais flexível.
- A EDA revelou um **viés de aquisição**: todas as imagens coloridas são de
  pneumonia e as imagens normais são bem maiores. Isso indica uma mudança de
  distribuição entre treino e teste e o risco de o modelo aprender atalhos.
- O K-Means não recuperou as classes (ARI de 0,005): agrupou as imagens pela
  aparência global, e não pela doença.
- **Modelo recomendado: SVM com kernel RBF sobre 100 componentes do PCA.**

A discussão completa, as limitações e a análise ética estão no notebook
(seção 10) e no relatório.

## Como executar

1. Abra `projeto_final_padroes_ia.ipynb` no [Google Colab](https://colab.research.google.com).
2. Use `Ambiente de execução > Executar tudo`. CPU é suficiente; a execução
   completa leva cerca de 30 minutos.

Para rodar localmente: `pip install -r requirements.txt` e abra o notebook no
Jupyter.

## Aviso

Projeto acadêmico. O modelo **não** deve ser usado para diagnóstico: ele foi
treinado com uma população restrita, apresenta muitos falsos positivos em
pulmões normais e não passou por validação clínica.
