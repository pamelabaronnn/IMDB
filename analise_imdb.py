import nltk
from nltk.stem.snowball import SnowballStemmer
from nltk.metrics import ConfusionMatrix
from nltk.classify import NaiveBayesClassifier
from nltk.classify.util import accuracy
from nltk.probability import FreqDist
import string
import random

# configurações iniciais
pontuacao = set(string.punctuation)
stemmer_en = SnowballStemmer('english')

# stopwords em inglês
stopwords_en = set([
    'i','me','my','we','our','you','your','he','him','his','she',
    'her','it','its','they','them','their','what','which','who',
    'this','that','these','those','am','is','are','was','were',
    'be','been','being','have','has','had','do','does','did','a',
    'an','the','and','but','if','or','as','of','at','by','for',
    'to','from','in','out','on','off','then','so','than','too',
    'very','can','will','just','should','now','also','would',
    'could','might','every','really','quite','still','much',
    'many','well','like','get','got','even','yet','already',
])

# base IMDb frases positivas
frases_positivas = [
    'this movie is absolutely wonderful and touching',
    'great film with amazing performances by all actors',
    'loved every single minute of this fantastic movie',
    'one of the best films i have ever seen in my life',
    'brilliant story and superb direction throughout the film',
    'outstanding performances and a moving storyline overall',
    'this film is a masterpiece of modern cinema today',
    'incredible visual effects and a compelling interesting story',
    'the acting was superb and the plot was very engaging',
    'a beautiful and heartwarming movie for all ages',
    'excellent screenplay with memorable and interesting characters',
    'this is a must watch film for every movie lover',
    'amazing direction and breathtaking cinematography throughout',
    'the story was captivating from beginning to end absolutely',
    'perfectly crafted film with great attention to detail',
    'loved the characters and the emotional depth of story',
    'truly remarkable filmmaking at its very best ever',
    'a wonderful experience that stayed with me long after',
    'fantastic performances from the entire brilliant cast',
    'this movie deserves all the awards it has received',
    'beautiful cinematography and deeply moving performances',
    'an unforgettable film that left me speechless amazed',
    'the director crafted a superb and engaging visual story',
    'a triumphant film filled with hope and wonderful moments',
    'this masterpiece left the audience cheering with delight',
]

# base IMDb frases negativas
frases_negativas = [
    'this movie is absolutely terrible and completely boring',
    'worst film i have ever wasted my time watching',
    'poor acting and a completely predictable and dull plot',
    'i cannot believe how bad this movie really turned out',
    'disappointing story with no character development whatsoever',
    'terrible direction and awful special effects throughout',
    'this film is a complete waste of time and money',
    'boring and uninspiring story from start to finish',
    'the plot made no sense and the acting was awful',
    'one of the worst movies i have seen in many years',
    'dreadful screenplay with forgettable and annoying characters',
    'avoid this movie at all costs it is really bad',
    'horrible direction and a very weak story line overall',
    'the film was painfully slow and utterly pointless boring',
    'poorly made film that fails on every single level',
    'hated the characters and the very lazy and bad writing',
    'a complete disaster of a film so disappointing',
    'a dreadful experience i will never forget so badly made',
    'pathetic performances from the entire poorly chosen cast',
    'this movie does not deserve any attention at all',
    'an incoherent mess with no plot direction or purpose',
    'i walked out of the theater feeling cheated and angry',
    'the actors seemed disinterested and the script was awful',
    'a trainwreck of a film that insults the viewer',
    'this embarrassment of a movie should never have been made',
]

# montar base rotulada
frases_imdb = (
    [(frase, 'positivo') for frase in frases_positivas] +
    [(frase, 'negativo') for frase in frases_negativas]
)


# PRE-PROCESSAMENTO

def preprocessar_imdb(texto):
    # remove pontuação stopwords e aplica stemização
    palavras = texto.lower().split()
    palavras = [p.strip(string.punctuation) for p in palavras]
    palavras = [
        stemmer_en.stem(p)
        for p in palavras
        if p not in stopwords_en and p not in pontuacao and len(p) > 1
    ]
    return palavras

frases_imdb_processadas = [
    (preprocessar_imdb(texto), sentimento)
    for (texto, sentimento) in frases_imdb
]

# frequência do vocabulário
todas_palavras_imdb = []
for (palavras, sentimento) in frases_imdb_processadas:
    todas_palavras_imdb.extend(palavras)

frequencia_imdb = FreqDist(todas_palavras_imdb)
palavras_unicas_imdb = set(frequencia_imdb.keys())

print('=' * 55)
print('EXERCICIO IMDB - ANALISE DE SENTIMENTOS')
print('=' * 55)
print()
print('Top 20 palavras mais frequentes:')
print(frequencia_imdb.most_common(20))


# SPLIT ESTRATIFICADO (80% treino / 20% teste por classe)

pos_processados = [(p, s) for (p, s) in frases_imdb_processadas if s == 'positivo']
neg_processados = [(p, s) for (p, s) in frases_imdb_processadas if s == 'negativo']

random.seed(42)
random.shuffle(pos_processados)
random.shuffle(neg_processados)

corte_pos = int(len(pos_processados) * 0.8)
corte_neg = int(len(neg_processados) * 0.8)

treino_imdb = pos_processados[:corte_pos] + neg_processados[:corte_neg]
teste_imdb = pos_processados[corte_pos:] + neg_processados[corte_neg:]

print()
print(f'Total de frases: {len(frases_imdb_processadas)}')
print(f'Treino: {len(treino_imdb)} frases | Teste: {len(teste_imdb)} frases')


# EXTRATOR DE CARACTERÍSTICAS

def extrair_caracteristicas_imdb(palavras):
    return {
        '%s' % palavra: (palavra in palavras)
        for palavra in palavras_unicas_imdb
    }

base_treino_imdb = [
    (extrair_caracteristicas_imdb(palavras), sentimento)
    for (palavras, sentimento) in treino_imdb
]

base_teste_imdb = [
    (extrair_caracteristicas_imdb(palavras), sentimento)
    for (palavras, sentimento) in teste_imdb
]


# TREINAMENTO E AVALIAÇÃO

classificador_imdb = NaiveBayesClassifier.train(base_treino_imdb)
acuracia_imdb = accuracy(classificador_imdb, base_teste_imdb)
print()
print(f'Acuracia: {acuracia_imdb:.2%}')

esperado_imdb = []
previsto_imdb = []
for (caract, sentimento) in base_teste_imdb:
    esperado_imdb.append(sentimento)
    previsto_imdb.append(classificador_imdb.classify(caract))

print()
print('Matriz de Confusao:')
print(ConfusionMatrix(esperado_imdb, previsto_imdb))
print('(linha = real; coluna = previsto)')

print()
print('Palavras mais informativas:')
classificador_imdb.show_most_informative_features(10)


# TESTE COM FRASES NOVAS

print()
print('=' * 55)
print('TESTE COM FRASES NOVAS')
print('=' * 55)

frases_novas = [
    ('this film was absolutely amazing and wonderful', 'positivo'),
    ('terrible movie with bad acting and boring plot', 'negativo'),
    ('a beautiful story that touched my heart deeply', 'positivo'),
    ('worst movie ever made completely disappointing', 'negativo'),
    ('great performances and an outstanding storyline', 'positivo'),
    ('horrible film with no plot and awful dialogue', 'negativo'),
    ('this masterpiece moved me to tears incredible', 'positivo'),
    ('a dreadful and boring waste of my precious time', 'negativo'),
]

acertos = 0
for (frase, sentimento_esperado) in frases_novas:
    palavras_proc = preprocessar_imdb(frase)
    caract = extrair_caracteristicas_imdb(palavras_proc)
    resultado = classificador_imdb.classify(caract)
    acerto = 'CORRETO' if resultado == sentimento_esperado else 'ERRADO'
    if resultado == sentimento_esperado:
        acertos += 1
    print(f'Frase: "{frase}"')
    print(f'Resultado: {resultado.upper()} | Esperado: {sentimento_esperado.upper()} [{acerto}]')
    print()

print(f'Acertos nas frases novas: {acertos}/{len(frases_novas)}')