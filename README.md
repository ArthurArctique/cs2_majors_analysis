# Résultats : prédire un round de CS2 pendant qu'il se joue

Toutes les 5 secondes d'un round, on prédit deux choses :

1. **qui va gagner le round**, les T ou les CT ;
2. **où la bombe sera posée** : sur A, sur B, ou pas du tout.

**Les données.** 233 matchs des six Majors de 2024 à 2026 (Copenhague, Shanghai, Austin, Budapest, Cologne, Singapour) : 10 215 rounds, une ligne toutes les 5 s. Chaque ligne décrit le round à cet instant : joueurs en vie, équipement, argent, positions, grenades, kills, bombe, score.

**Le modèle.** Un **GRU** : un réseau de neurones qui lit le round dans l'ordre, en gardant une mémoire de ce qu'il a vu. À chaque ligne, il donne la probabilité que les T gagnent et celle de chaque site. Il ne voit jamais la suite du round.

**La mesure.** 20 % des rounds sont gardés pour un test final, pas encore fait. Chacun des 8 172 autres rounds est prédit par un GRU qui n'a jamais vu son match (validation croisée sur 10 paquets de matchs).

## Le résultat

| Bonnes réponses, sur 8 172 rounds | GRU | Sans modèle |
|---|---|---|
| Qui gagne, à chaque ligne | **74,8 %** | 72,9 % : le camp qui a le plus de joueurs en vie gagne ; à nombre égal, le mieux équipé |
| Où la bombe sera posée, avant la pose | **60,8 %** | 48,6 % : toujours « pas de pose » |

- **Pour le vainqueur, compter les joueurs en vie suffit presque.** Le GRU ne fait que 2 points de mieux que cette règle.
- **Pour le site, le GRU gagne 12 points.** Il lit où sont les joueurs.

![Bonnes réponses selon la seconde du round](figures/par_seconde.png)

*À chaque seconde, la part de bonnes réponses sur les rounds qui durent jusque-là (au moins 200). Les courbes viennent des prédictions sauvegardées de la campagne, qui mélangent 4 réseaux ; un GRU seul fait 0,2 point de moins sur le vainqueur et 0,5 de moins sur le site.*

| | 0 s | 30 s | 60 s | 90 s | 120 s |
|---|---|---|---|---|---|
| Qui gagne : modèle | 63,5 % | 70,8 % | 77,8 % | 84,3 % | 92,2 % |
| Qui gagne : sans modèle | 62,7 % | 69,0 % | 75,2 % | 81,9 % | 86,4 % |
| Site : modèle | 47,8 % | 59,4 % | 67,2 % | 76,3 % | |
| Site : sans modèle | 47,2 % | 47,0 % | 48,8 % | 52,7 % | |

À 120 s, la bombe est toujours posée : sans pose, un round s'arrête à 1 min 55.

## Avant le round, l'équipement dit presque tout

À 0 s, avant le premier contact, le modèle trouve le vainqueur dans 63,5 % des rounds, et la règle « le mieux équipé gagne » dans 62,7 %. Le modèle qui ne voit qu'une ligne par round (dossier `modeles_rounds` de la branche `modele_Python`) ne fait pas mieux : 63,2 %, contre 63,3 % pour le modèle à 0 s, sur les 6 591 rounds que les deux ont en commun.

## Ce qui compte dans les données

On donne au modèle les familles de colonnes une à une. Mesure faite avec le meilleur réseau de la campagne, un Transformer, en validation croisée sur 5 paquets de matchs.

| Ce que voit le modèle | Colonnes | Qui gagne | Site |
|---|---|---|---|
| la carte et le temps | 12 | 57,8 % | 48,7 % |
| + l'économie du début de round | 29 | 63,9 % | 49,2 % |
| + l'historique du match | 39 | 63,1 % | 49,0 % |
| + les joueurs en vie et leur équipement | 68 | **74,3 %** | 51,8 % |
| + les positions et les mouvements | 86 | 74,7 % | **60,8 %** |
| + les grenades, les kills et la bombe | 124 | 74,7 % | 60,9 % |

Deux familles font presque tout : les joueurs en vie pour le vainqueur (+11 points), les positions pour le site (+9 points).

## Un GRU suffit

La campagne du 18 décembre a entraîné 266 réseaux : des GRU, des LSTM et des Transformers, de 20 000 à 1,1 million de poids. Les 25 réglages essayés font tous entre 74,2 et 74,7 % sur le vainqueur, et entre 60,1 et 61,1 % sur le site. Mélanger 4 réseaux n'ajoute que 0,2 point sur le vainqueur et 0,5 sur le site. Le notebook garde donc un seul GRU, de 64 324 poids.

## Refaire le calcul

Ouvrir [`resultats.ipynb`](resultats.ipynb) et tout lancer : environ une minute sur la carte graphique. Il faut :

- le fichier `temporel/sortie/5s/csv/tous_les_matchs.parquet` à la racine du dépôt, fabriqué par la branche `pipeline` (Git ne le suit pas) ;
- Python avec polars, numpy, scikit-learn, matplotlib et PyTorch.

Le notebook entraîne chaque GRU pendant 8 époques ; la campagne l'arrêtait à sa meilleure époque. On attend donc les mêmes chiffres, à quelques dixièmes près.

## À savoir

- Les pourcentages comptent des lignes : un round long pèse plus qu'un round court.
- Le test (20 % des rounds) n'a pas encore servi. Ses rounds sont tirés au hasard, donc leurs matchs sont aussi dans l'entraînement : son score sera un peu optimiste.
- Les chiffres de ce README viennent de la campagne du 18 décembre, lancée avec `gru_temporel/gru.ipynb` sur la branche `modele_Python`.
