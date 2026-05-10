# Exercício IMDb

Classifica frases de opinião sobre filmes como **positivo** ou **negativo** usando Python e NLTK com o dataset IMDb.

---
### Pâmela Baron
---

## Pré-requisitos

**1. Python instalado**


**2. Instalar o NLTK**
```
pip install nltk
```

---

## O que o código faz

| Etapa | O que acontece |
|---|---|
| 1 | Pré-processamento — remove pontuação e stopwords em inglês |
| 2 | Stemização com SnowballStemmer ("amazing" → "amaz") |
| 3 | Conta frequência das palavras com FreqDist |
| 4 | Split estratificado — 80% treino / 20% teste por classe |
| 5 | Treina o classificador Naive Bayes |
| 6 | Calcula acurácia e exibe a Matriz de Confusão |
| 7 | Testa o modelo com 8 frases novas |

---

## Resultado esperado

```
Acuracia: 60.00%

          | negativo | positivo |
negativo  |    3     |    2     |
positivo  |    2     |    3     |

Acertos nas frases novas: 8/8
```



