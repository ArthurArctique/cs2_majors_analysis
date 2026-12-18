# Interprétation des résultats

Toutes les 5 secondes d'un round de CS2, on prédit deux choses :

1. **qui va gagner le round**, les T ou les CT ;
2. **où la bombe sera posée** : sur A, sur B, ou pas du tout.

**Les données.** 233 matchs des six Majors de 2024 à 2026 (Copenhague, Shanghai, Austin, Budapest, Cologne, Singapour) : 10 215 rounds, une ligne toutes les 5 s. Chaque ligne décrit le round à cet instant : joueurs en vie, équipement, argent, positions, grenades, kills, bombe, score. Leur origine est dans [donnees.md](donnees.md).

| Modèle | Où | Qui gagne | Site |
|---|---|---|---|
| Réseau de neurones (R, `neuralnet`) | `analyse_cs2.R`, première partie | n'a jamais tourné | n'a jamais tourné |
| Forêt aléatoire (R, `ranger`) | `analyse_cs2.R`, partie Random Forest | **74,9 %** | **60,3 %** |
| GRU (Python, bonus) | `bonus_python/` | **74,5 %** | **60,7 %** |
| Sans modèle | | 74 % : le camp qui a le plus de joueurs en vie gagne ; à nombre égal, le mieux équipé | 48 % : toujours « pas de pose » |

## 1. Le réseau de neurones (R)

La première partie d'`analyse_cs2.R` entraîne un réseau de neurones avec le package `neuralnet`, sur les deux cibles à la fois. Il n'a jamais tourné jusqu'au bout : trop lourd pour nos ordinateurs (129 504 lignes d'entraînement, 126 colonnes après l'encodage). Il n'a donc pas de résultat.

## 2. La forêt aléatoire (R)

**Le modèle.** Deux forêts de 500 arbres (package `ranger`) : une pour le vainqueur, une pour le site. Chaque ligne est prédite seule, sans les secondes précédentes du round. La forêt du site n'apprend que sur les lignes d'avant la pose. Le script retire les noms des équipes et des AWPers, `T_gagne` (le vainqueur écrit autrement), `avant_pose` et les lignes incomplètes.

**La mesure.** 174 matchs (75 %) servent à l'entraînement, les 59 autres au test : 44 866 lignes pour le vainqueur, 37 614 lignes d'avant la pose pour le site. Un match n'est jamais des deux côtés.

| Bonnes réponses, sur les 59 matchs de test | Forêt | Sans modèle |
|---|---|---|
| Qui gagne, à chaque ligne | **74,9 %** | 74,1 % |
| Où la bombe sera posée, avant la pose | **60,3 %** | 48,4 % |

| | 0 s | 30 s | 60 s | 90 s | 120 s |
|---|---|---|---|---|---|
| Qui gagne : forêt | 62,8 % | 71,0 % | 76,8 % | 85,1 % | 93,3 % |
| Qui gagne : sans modèle | 64,0 % | 70,5 % | 76,0 % | 82,6 % | 88,5 % |
| Site : forêt | 45,9 % | 57,8 % | 65,4 % | 75,9 % | |
| Site : sans modèle | 47,3 % | 47,0 % | 47,9 % | 52,4 % | |

- **Pour le vainqueur, la forêt ne fait même pas 1 point de mieux que la règle.** Elle donne la même réponse qu'elle sur 85 % des lignes, et fait un peu moins bien à 0 s. Elle ne creuse l'écart qu'en fin de round.
- **Pour le site, elle gagne 12 points.** Elle confond rarement A et B (7 % des cas). Son erreur, c'est de répondre « pas de pose » une fois sur deux quand la bombe sera posée : tant que les T n'ont pas choisi leur site, rien ne les trahit.

Les 10 variables les plus utilisées (importance d'impureté) :

| | Qui gagne | Site |
|---|---|---|
| 1 | `avantage_materiel` | `orientation_T` |
| 2 | `avantage_numerique` | `orientation_bombe` |
| 3 | `equip_vivants_T` | `avantage_materiel` |
| 4 | `equip_vivants_CT` | `indice_attaque_A` |
| 5 | `armure_vivants_CT` | `presence_B` |
| 6 | `log_ratio_equip` | `equip_vivants_T` |
| 7 | `armes_principales_T` | `presence_A` |
| 8 | `armure_vivants_T` | `rating_awp_T_prec` |
| 9 | `valeur_equip_debut_T` | `rating_awp_CT_prec` |
| 10 | `armes_principales_CT` | `log_ratio_equip` |

Pour le vainqueur, les dix disent la même chose : combien de joueurs sont en vie et ce qu'ils portent. C'est la règle « sans modèle », écrite de dix façons. Pour le site, la forêt regarde d'abord la position des T entre A et B, celle de la bombe et le poids de chaque camp autour des sites.

## 3. Le GRU (Python, bonus)

**Le modèle.** Un GRU : un réseau de neurones qui lit le round dans l'ordre, en gardant une mémoire de ce qu'il a vu. À chaque ligne, il donne la probabilité que les T gagnent et celle de chaque site. Il ne voit jamais la suite du round.

**La mesure.** 20 % des rounds sont gardés pour un test final, pas encore fait. Chacun des 8 172 autres rounds est prédit par un GRU qui n'a jamais vu son match (validation croisée sur 10 paquets de matchs).

| Bonnes réponses, sur 8 172 rounds | GRU | Sans modèle |
|---|---|---|
| Qui gagne, à chaque ligne | **74,5 %** | 72,9 % |
| Où la bombe sera posée, avant la pose | **60,7 %** | 48,6 % |

![Bonnes réponses selon la seconde du round](bonus_python/figures/par_seconde.png)

*À chaque seconde, la part de bonnes réponses sur les rounds qui durent jusque-là (au moins 200).*

| | 0 s | 30 s | 60 s | 90 s | 120 s |
|---|---|---|---|---|---|
| Qui gagne : GRU | 63,6 % | 70,2 % | 77,1 % | 84,0 % | 91,7 % |
| Qui gagne : sans modèle | 62,7 % | 69,0 % | 75,2 % | 81,9 % | 86,4 % |
| Site : GRU | 47,6 % | 58,3 % | 65,7 % | 75,5 % | |
| Site : sans modèle | 47,2 % | 47,0 % | 48,8 % | 52,7 % | |

À 120 s, la bombe est toujours posée : sans pose, un round s'arrête à 1 min 55.

**Avant le round, l'équipement dit presque tout.** À 0 s, avant le premier contact, le GRU trouve le vainqueur dans 63,6 % des rounds, et la règle « le mieux équipé gagne » dans 62,7 %. Un modèle qui ne voit qu'une ligne par round ne fait pas mieux : 63,2 %, contre 63,3 % pour les réseaux à 0 s, sur les 6 591 rounds qu'ils ont en commun.

**Ce qui compte dans les données.** On donne au modèle les familles de colonnes une à une (validation croisée sur 5 paquets de matchs) :

| Ce que voit le modèle | Colonnes | Qui gagne | Site |
|---|---|---|---|
| la carte et le temps | 12 | 57,8 % | 48,7 % |
| + l'économie du début de round | 29 | 63,9 % | 49,2 % |
| + l'historique du match | 39 | 63,1 % | 49,0 % |
| + les joueurs en vie et leur équipement | 68 | **74,3 %** | 51,8 % |
| + les positions et les mouvements | 86 | 74,7 % | **60,8 %** |
| + les grenades, les kills et la bombe | 124 | 74,7 % | 60,9 % |

Deux familles font presque tout : les joueurs en vie pour le vainqueur (+11 points), les positions pour le site (+9 points).

**Un GRU suffit.** 266 réseaux ont été entraînés : des GRU, des LSTM et des Transformers, de 20 000 à 1,1 million de poids. Les 25 réglages essayés font tous entre 74,2 et 74,7 % sur le vainqueur, et entre 60,1 et 61,1 % sur le site. Mélanger 4 réseaux n'ajoute que 0,2 point sur le vainqueur et 0,5 sur le site. On garde donc un seul GRU, de 64 324 poids. Il est sur Hugging Face ([ArthurArctique/cs2_majors_gru](https://huggingface.co/ArthurArctique/cs2_majors_gru)), et `bonus_python/inference.ipynb` l'applique aux fichiers `par_match/`.

## 4. Ce qu'on retient

- **Deux modèles très différents arrivent au même endroit.** La forêt voit chaque ligne seule, le GRU lit tout le round avec une mémoire : environ 75 % pour le vainqueur et 60 % pour le site dans les deux cas. Ce qui compte, c'est l'état du round à l'instant : la mémoire du GRU n'apporte presque rien.
- **Le vainqueur se lit dans les joueurs en vie et leur équipement.** Compter les joueurs en vie fait déjà 74 % ; les modèles n'ajoutent que 1 à 2 points. Le reste se joue sur ce que les données ne voient pas : la visée, les duels, les décisions.
- **Le site se lit dans les positions.** Les deux modèles gagnent 12 points sur « toujours pas de pose », grâce à la position des T entre A et B et au poids de chaque camp autour des sites.
- **Avant le premier contact, l'équipement dit presque tout.** À 0 s, modèles et règle trouvent le vainqueur dans 63 à 64 % des rounds.

## À savoir

- Les pourcentages comptent des lignes : un round long pèse plus qu'un round court.
- La forêt et le GRU ne sont pas mesurés de la même façon (25 % des matchs en test pour l'une, validation croisée sur 10 paquets de matchs pour l'autre) : leurs chiffres se comparent à un point près, pas au dixième.
- La forêt ne prédit pas les pistol rounds (rounds 1 et 13) : sans round précédent dans le camp, leurs colonnes `_prec` sont vides et le script retire ces lignes (10 % des données).
- L'erreur « out-of-bag » de ranger (97,5 % de bonnes réponses) ne vaut rien ici : les lignes d'un même round se ressemblent et ont le même vainqueur, chaque arbre a vu les voisines. Seul le test sur des matchs jamais vus compte.
- Le test final du GRU (20 % des rounds) n'a pas encore servi. Ses rounds sont tirés au hasard, donc leurs matchs sont aussi dans l'entraînement : son score sera un peu optimiste.
