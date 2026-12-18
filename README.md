<h1>
  CS2 Majors Analysis
  <img src="https://github.com/ArthurArctique/cs2_majors_analysis/blob/main/cs2.png" align="Center" height="90" alt="Logo du projet">
</h1>




> Des démos de Counter-Strike 2 aux données d'entraînement : prédire **qui gagne un round** et **où la bombe est posée**.

À partir des démos (`.dem`) des Majors de Counter-Strike 2, ce dépôt fabrique des tables de données prêtes pour l'apprentissage automatique. Chaque round de chaque match est décrit par ce que l'on sait **au début du round** (économie, équipement, historique des rounds précédents, carte…), avec deux cibles à prédire :

- `vainqueur` : le camp qui gagne le round, `T` ou `CT` ;
- `site` : le site où la bombe est posée (`0` : pas de pose, `1` : A, `2` : B).

## Sommaire

1. [Counter-Strike 2 en bref](#1-counter-strike-2-en-bref)
2. [Historique](#2-historique)
3. [Les règles en détail](#3-les-règles-en-détail)
4. [Les Majors](#4-les-majors)
5. [Le projet](#5-le-projet)
6. [Démarrer](#6-démarrer)
7. [Les données](#7-les-données)
8. [Dans le dépôt](#8-dans-le-dépôt)
9. [Résultats Python](#9-résultats-python)
10. [Résultats R](#10-résultats-r)

---

## 1. Counter-Strike 2 en bref

Counter-Strike 2 (CS2) est un jeu de tir tactique en équipe, vu à la première personne. Deux équipes de **5 joueurs** s'affrontent : les **terroristes** (T) cherchent à poser une bombe, les **antiterroristes** (CT) cherchent à l'en empêcher. Il n'y a pas de réapparition pendant un round : un joueur éliminé attend le round suivant.

Ce qui rend le jeu intéressant pour l'analyse de données :

- **Une économie** : on gagne de l'argent à chaque round, et on choisit entre acheter beaucoup (armes, armure, grenades) ou économiser pour le round suivant.
- **Un format découpé en rounds** : un match est une suite d'événements courts, chacun avec un vainqueur.
- **Des démos** : chaque match professionnel est enregistré dans un fichier `.dem`. On y retrouve, tick par tick, les positions, les armes, les grenades, les kills et l'argent de chaque joueur.

## 2. Historique

| Année | Étape |
|---|---|
| 1999 | **Counter-Strike** naît comme modification (mod) de *Half-Life*, créée par Minh « Gooseman » Le et Jess « Cliffe » Cliffe. |
| 2000 | Valve rachète le mod et son équipe, et sort la première version commerciale. |
| 2003-2004 | **Counter-Strike 1.6**, puis **Condition Zero** et **Source**. Le 1.6 reste pendant des années la référence de la scène compétitive. |
| 2012 | **CS:GO** (*Global Offensive*) sort en août. |
| 2013 | Valve lance les **Majors** : le premier est le DreamHack Winter 2013, remporté par Fnatic. |
| 2023 | **CS2** sort en septembre, sur le moteur Source 2, et remplace CS:GO. Le dernier Major de CS:GO est Paris 2023. |
| 2024 | Le **PGL Major Copenhague** est le premier Major de CS2. |

CS2 a changé plusieurs choses par rapport à CS:GO. Le moteur Source 2 apporte un nouveau système de mise à jour des actions de jeu (le *sub-tick*) et des fumées qui réagissent à leur environnement. Le format des matchs passe de 30 rounds maximum (MR15) à **24 rounds maximum (MR12)**, ce qui est utilisé dans toutes les données de ce dépôt.

## 3. Les règles en détail

Ces règles décrivent le mode compétitif tel qu'il se joue dans les Majors. Les montants sont ceux du jeu standard ; un règlement de tournoi peut en ajuster certains.

### 3.1 Les camps et les objectifs

| | Terroristes (T) | Antiterroristes (CT) |
|---|---|---|
| Objectif | Poser la bombe sur le **site A** ou le **site B** et la faire exploser, ou éliminer l'équipe adverse | Empêcher la pose, désamorcer la bombe, ou éliminer l'équipe adverse |
| Matériel particulier | L'un des joueurs porte la bombe | Kit de désamorçage (achetable) |
| Pistolet de départ | Glock-18 | USP-S ou P2000 |

### 3.2 Comment un round est gagné

Un round se termine dès qu'une de ces conditions est remplie :

| Vainqueur | Condition |
|---|---|
| **T** | Les 5 CT sont éliminés (si la bombe n'a pas été désamorcée) |
| **T** | La bombe explose |
| **CT** | Les 5 T sont éliminés, **sans que la bombe soit posée** |
| **CT** | La bombe est désamorcée |
| **CT** | Le temps du round s'écoule sans que la bombe soit posée |

Si la bombe est posée et que tous les T sont éliminés, les CT doivent encore la désamorcer avant l'explosion pour gagner.

### 3.3 Le déroulement d'un round

| Phase | Durée | Ce qui se passe |
|---|---|---|
| **Freeze time** | 15 s | Les joueurs sont immobiles et achètent leur équipement. À la fin, le round démarre. C'est à cet instant que la pipeline « un round = une ligne » prend sa photo. |
| **Round** | 1 min 55 s | Les deux équipes s'affrontent. |
| **Bombe plantée** | 40 s | Après la pose, les CT ont 40 secondes pour la désamorcer. |
| **Désamorçage** | 10 s (5 s avec un kit) | Le joueur doit rester immobile pendant tout le désamorçage. |

### 3.4 Le match

- **24 rounds maximum**. L'équipe qui gagne **13 rounds** remporte la carte.
- **Mi-temps** après 12 rounds : les équipes **changent de camp**, et chaque joueur repart avec 800 $ et un pistolet de départ.
- **Prolongation** si le score est de 12-12 : on joue des séries de **6 rounds** (3 par camp). Une équipe doit alors atteindre **16 rounds**, puis 19, 22… si les prolongations s'enchaînent. L'argent de départ de la prolongation est fixé par le règlement (en général 10 000 $ par joueur).
- Les premiers rounds de chaque mi-temps (les rounds 1 et 13) sont des **pistol rounds**, joués avec 800 $ par joueur.

C'est ce qui permet à la pipeline de contrôler qu'une démo est complète : un score de carte terminée est 13 à 11 au plus, ou 16, 19, 22… en prolongation.

### 3.5 L'économie

#### Argent de départ et plafond

- Chaque joueur commence la mi-temps avec **800 $**.
- L'argent d'un joueur est plafonné à **16 000 $**.

#### Gains d'un round

| Événement | Gain (par joueur de l'équipe) |
|---|---|
| Victoire par élimination, ou CT qui gagne au temps | 3 250 $ |
| Victoire T par explosion de la bombe | 3 500 $ |
| Victoire CT par désamorçage | 3 500 $ |
| Défaite : bonus de défaite | 1 400 $, puis +500 $ à chaque défaite consécutive, jusqu'à **3 400 $** |
| Défaite des T avec la bombe posée | +800 $ en plus du bonus de défaite |
| Désamorçage réussi | +300 $ pour le joueur qui désamorce |

Le **bonus de défaite** est la mécanique centrale de l'économie : une équipe qui perd plusieurs rounds d'affilée gagne un peu plus d'argent à chaque fois, ce qui lui permet de s'acheter un meilleur équipement. Il retombe d'un cran quand elle gagne un round.

#### Argent gagné par les kills

| Arme du kill | Gain |
|---|---|
| Fusil d'assaut, pistolet, grenade | 300 $ |
| Pistolet-mitrailleur | 600 $ |
| Fusil à pompe | 900 $ |
| AWP | 100 $ |
| Couteau | 1 500 $ |

#### Quelques prix d'achat

| Équipement | Prix |
|---|---|
| Glock-18, USP-S | 200 $ |
| Desert Eagle | 700 $ |
| Galil AR | 1 800 $ |
| FAMAS | 2 050 $ |
| AK-47 | 2 700 $ |
| M4A4, M4A1-S | 2 900 $ |
| AWP | 4 750 $ |
| Kevlar | 650 $ |
| Kit de désamorçage | 400 $ |

Les grenades coûtent entre 50 $ et 500 $ : leurre, flash, fumigène, HE, cocktail Molotov (T) et incendiaire (CT).

#### Les types d'achat de ce projet

La pipeline classe l'équipement de chaque équipe à la fin du freeze time en six niveaux, d'après la valeur de ce qu'elle a acheté :

| `type_achat` | Valeur de l'équipement |
|---|---|
| `pistol` | Premier round de chaque mi-temps (rounds 1 et 13) |
| `full_eco` | Moins de 5 000 $ |
| `eco` | De 5 000 à 10 000 $ |
| `force` | De 10 000 à 20 000 $ |
| `buy` | 20 000 $ ou plus, sans AWP |
| `full_buy` | 20 000 $ ou plus, avec au moins une AWP |

Le vocabulaire des joueurs correspond à ces niveaux : une équipe qui **économise** (*eco*) refuse d'acheter pour avoir un meilleur équipement au round suivant, une équipe qui **force** (*force-buy*) dépense tout malgré un budget insuffisant, et une équipe qui **joue en full-buy** a tout l'équipement.

### 3.6 Les cartes

Les matchs se jouent sur des cartes de la **map pool** active, définie et mise à jour par Valve. Les sept cartes de la pool du Major de Cologne 2026 sont :

> Ancient, Anubis, Dust II, Inferno, Mirage, Nuke, Overpass

La pool change d'un Major à l'autre : Cache a par exemple été jouée à Singapour 2026. La pipeline reconnaît les dix cartes suivantes : Ancient, Anubis, Cache, Dust II, Inferno, Mirage, Nuke, Overpass, Train, Vertigo.

### 3.7 Les séries et le choix des cartes

Un affrontement entre deux équipes est une **série** :

| Série | Cartes jouées | Vainqueur |
|---|---|---|
| **BO1** | 1 | Gagne la carte |
| **BO3** | Jusqu'à 3 | Premier à 2 cartes |
| **BO5** | Jusqu'à 5 | Premier à 3 cartes |

Les cartes sont choisies par un **veto** : les équipes bannissent et choisissent à tour de rôle, et la dernière carte restante est la carte décisive. Dans les données, les cartes d'une même série sont numérotées `-m1`, `-m2`, `-m3` dans le nom des démos (par exemple `mouz-vs-spirit-m3-dust2`).

## 4. Les Majors

Un **Major** est un tournoi parrainé par Valve et organisé par un organisateur tiers. C'est la compétition la plus prestigieuse du jeu : 1 250 000 $ de dotation, et un titre qui reste dans l'histoire des joueurs.

### Le format

Les Majors récents se jouent en deux grandes phases :

1. **Des stages suisses** : les équipes affrontent des adversaires de même bilan. On est qualifié après trois victoires, éliminé après trois défaites. Les premiers matchs sont des BO1, les matchs qui qualifient ou éliminent sont des BO3.
2. **Les playoffs** : 8 équipes, élimination directe, en BO3. La **finale est un BO5** depuis Budapest 2025.

Depuis Austin 2025, 32 équipes participent, avec trois stages suisses ; les Majors de 2024 réunissaient 24 équipes. Le classement mondial de Valve avant chaque Major est conservé dans [`commun/top10_valve.csv`](commun/top10_valve.csv).

### Les Majors de CS2

| Major | Dates | Vainqueur | Finaliste | Score |
|---|---|---|---|---|
| PGL Major Copenhague 2024 | 17-31 mars 2024 | Natus Vincere | FaZe Clan | 2-1 |
| Perfect World Shanghai Major 2024 | 30 nov. - 15 déc. 2024 | Team Spirit | FaZe Clan | 2-1 |
| BLAST.tv Austin Major 2025 | 3-22 juin 2025 | Team Vitality | The MongolZ | 2-1 |
| StarLadder Budapest Major 2025 | 24 nov. - 14 déc. 2025 | Team Vitality | FaZe Clan | 3-1 |
| IEM Cologne Major 2026 | 2-21 juin 2026 | Team Falcons | FURIA | 3-0 |
| PGL Major Singapour 2026 | 25 nov. - 13 déc. 2026 | FURIA | Natus Vincere | 3-1 |

Le Major de Singapour est le premier organisé en Asie du Sud-Est, et le premier titre de Major pour FURIA, première organisation brésilienne à en remporter un.

## 5. Le projet

### La question

Peut-on prédire le résultat d'un round de CS2 à partir de ce que l'on sait **avant qu'il commence** ? Une ligne de données ne contient que ce qui est connu à la fin du freeze time (équipement acheté, argent, score, carte, camp) et des statistiques mesurées sur les **rounds précédents** de la même équipe (`_prec`). Rien de ce qui se passe pendant le round n'entre dans les variables : le modèle ne triche pas.

### Les deux jeux de données

| | [un_round_une_ligne](un_round_une_ligne) | [temporel](temporel) |
|---|---|---|
| **Une ligne** | un round, vu à la fin du freeze time | 5 secondes d'un round |
| **Résultat** | un seul CSV | un CSV par match, équipes anonymisées |
| **Pour** | les modèles simples dans R | le GRU dans PyTorch, et les modèles simples dans R |
| **Explications** | [VARIABLES.md](un_round_une_ligne/VARIABLES.md) | [VARIABLES.md](temporel/VARIABLES.md) |

### Les variables

Les colonnes se regroupent par thème : contexte (carte, équipes), économie (`type_achat_*`, `depense_*`, `gain_*_prec`), grenades (`flash_*_prec`, `smoke_*_prec`, aveuglements…), historique des rounds précédents et préférences de site (`preference_A_T`). La liste complète est dans les deux fichiers `VARIABLES.md`.

### Les précautions

- **Pas de fuite d'information** : les variables du round en cours ne servent jamais d'entrée, seulement les rounds précédents.
- **Jeu de test** : les matchs d'un même confrontement ne se séparent jamais entre entraînement et test. La colonne `match` sert à ça, et `jeu` vaut `train` ou `test`.
- **Équipes anonymisées** dans la version temporelle : `equipe_1` et `equipe_2`, sans le nom des AWPers.

## 6. Démarrer

Il faut Python 3.11 ou plus récent.

```bash
git clone -b pipeline https://github.com/ArthurArctique/cs2_majors_analysis.git
cd cs2_majors_analysis
pip install -r requirements.txt

# données temporelles : une ligne toutes les 5 secondes
python temporel/pipeline_temporel.py --destination dossier_des_csv

# données par round : une ligne par round
python un_round_une_ligne/pipeline_rounds.py demos
```

Le mode d'emploi complet (démos locales, réglages, relance, temps de calcul) est dans [UTILISATION.md](UTILISATION.md).

## 7. Les données

- Les **démos originales** (`.dem`) sont sur Kaggle, dans deux jeux de données : [projet-st11-stage3](https://www.kaggle.com/datasets/malekbennabi/projet-st11-stage3) (304 démos, 137 Go) et [projet-st11](https://www.kaggle.com/datasets/malekbennabi/projet-st11) (94 démos, 44 Go).
- Les **tables produites** (`.parquet`) sont sur [Hugging Face](https://huggingface.co/datasets/Malekbennabi3/CS2_MAJOR), dans `par_match/` (intervalles de 5 s) et `un_round_une_ligne/` (un round par ligne).

Le détail est dans [DONNEES.md](DONNEES.md).

## 8. Dans le dépôt

```
commun/
    calculs.py              lire une démo : rounds, carte, économie, rating
    matchs.py               trouver les démos (dossier, zip, Kaggle) et les traiter match par match
    top10_valve.csv         le top 10 du classement Valve avant chaque Major
un_round_une_ligne/
    pipeline_rounds.ipynb   à lancer
    pipeline_rounds.py      la même chose dans un terminal
    calculs_rounds.py       les colonnes d'un round
    02_dem_vers_csv.ipynb   les calculs expliqués pas à pas, sur une démo
    VARIABLES.md            la liste des colonnes
    exemple/                un exemple de résultat, pour une démo
temporel/
    pipeline_temporel.ipynb à lancer, avec les exemples PyTorch et R
    pipeline_temporel.py    la même chose dans un terminal
    calculs_temporel.py     les colonnes d'une ligne
    VARIABLES.md            la temporalité, les variables ajoutées et recodées
```

Les premiers essais (notebooks 00 et 01, tables brutes d'awpy, démo d'exemple) sont sur la branche `data/demos`.

## Outils

Les démos sont lues avec [awpy](https://github.com/pnxenopoulos/awpy) 3.5.0 et les tables sont calculées avec [Polars](https://pola.rs).

## 9. Résultats Python

*Prédire un round de CS2 pendant qu'il se joue. Le code est dans [`resultats_python/`](resultats_python/).*

Toutes les 5 secondes d'un round, on prédit deux choses :

1. **qui va gagner le round**, les T ou les CT ;
2. **où la bombe sera posée** : sur A, sur B, ou pas du tout.

**Les données.** 233 matchs des six Majors de 2024 à 2026 (Copenhague, Shanghai, Austin, Budapest, Cologne, Singapour) : 10 215 rounds, une ligne toutes les 5 s. Chaque ligne décrit le round à cet instant : joueurs en vie, équipement, argent, positions, grenades, kills, bombe, score.

**Le modèle.** Un **GRU** : un réseau de neurones qui lit le round dans l'ordre, en gardant une mémoire de ce qu'il a vu. À chaque ligne, il donne la probabilité que les T gagnent et celle de chaque site. Il ne voit jamais la suite du round.

**La mesure.** 20 % des rounds sont gardés pour un test final, pas encore fait. Chacun des 8 172 autres rounds est prédit par un GRU qui n'a jamais vu son match (validation croisée sur 10 paquets de matchs).

### Le résultat

| Bonnes réponses, sur 8 172 rounds | GRU | Sans modèle |
|---|---|---|
| Qui gagne, à chaque ligne | **74,5 %** | 72,9 % : le camp qui a le plus de joueurs en vie gagne ; à nombre égal, le mieux équipé |
| Où la bombe sera posée, avant la pose | **60,7 %** | 48,6 % : toujours « pas de pose » |

- **Pour le vainqueur, compter les joueurs en vie suffit presque.** Le GRU ne fait même pas 2 points de mieux que cette règle.
- **Pour le site, le GRU gagne 12 points.** Il lit où sont les joueurs.

![Bonnes réponses selon la seconde du round](resultats_python/figures/par_seconde.png)

*À chaque seconde, la part de bonnes réponses sur les rounds qui durent jusque-là (au moins 200). C'est la figure du notebook.*

| | 0 s | 30 s | 60 s | 90 s | 120 s |
|---|---|---|---|---|---|
| Qui gagne : modèle | 63,6 % | 70,2 % | 77,1 % | 84,0 % | 91,7 % |
| Qui gagne : sans modèle | 62,7 % | 69,0 % | 75,2 % | 81,9 % | 86,4 % |
| Site : modèle | 47,6 % | 58,3 % | 65,7 % | 75,5 % | |
| Site : sans modèle | 47,2 % | 47,0 % | 48,8 % | 52,7 % | |

À 120 s, la bombe est toujours posée : sans pose, un round s'arrête à 1 min 55.

### Avant le round, l'équipement dit presque tout

À 0 s, avant le premier contact, le modèle trouve le vainqueur dans 63,6 % des rounds, et la règle « le mieux équipé gagne » dans 62,7 %. Le modèle qui ne voit qu'une ligne par round (dossier `modeles_rounds` de la branche `modele_Python`) ne fait pas mieux : sur les 6 591 rounds que les deux ont en commun, il trouve 63,2 %, contre 63,3 % pour les réseaux de la campagne à 0 s.

### Ce qui compte dans les données

On donne au modèle les familles de colonnes une à une. Mesure faite avec le Transformer arrivé en tête du premier tour de la campagne, en validation croisée sur 5 paquets de matchs.

| Ce que voit le modèle | Colonnes | Qui gagne | Site |
|---|---|---|---|
| la carte et le temps | 12 | 57,8 % | 48,7 % |
| + l'économie du début de round | 29 | 63,9 % | 49,2 % |
| + l'historique du match | 39 | 63,1 % | 49,0 % |
| + les joueurs en vie et leur équipement | 68 | **74,3 %** | 51,8 % |
| + les positions et les mouvements | 86 | 74,7 % | **60,8 %** |
| + les grenades, les kills et la bombe | 124 | 74,7 % | 60,9 % |

Deux familles font presque tout : les joueurs en vie pour le vainqueur (+11 points), les positions pour le site (+9 points).

### Un GRU suffit

La campagne du 18 décembre a entraîné 266 réseaux : des GRU, des LSTM et des Transformers, de 20 000 à 1,1 million de poids. Les 25 réglages essayés font tous entre 74,2 et 74,7 % sur le vainqueur, et entre 60,1 et 61,1 % sur le site. Mélanger 4 réseaux n'ajoute que 0,2 point sur le vainqueur et 0,5 sur le site. Le notebook garde donc un seul GRU, de 64 324 poids.

### Refaire le calcul

Ouvrir [`resultats_python.ipynb`](resultats_python/resultats_python.ipynb) et tout lancer : moins d'une minute sur la carte graphique. Il faut :

- le fichier `temporel/sortie/5s/csv/tous_les_matchs.parquet` à la racine du dépôt, fabriqué par la branche `pipeline` (Git ne le suit pas) ;
- Python avec polars, numpy, scikit-learn, matplotlib et PyTorch.

Le notebook entraîne chaque GRU pendant 8 époques et trouve 74,5 % sur le vainqueur et 60,7 % sur le site. La campagne, qui arrêtait chaque GRU à sa meilleure époque, trouvait 74,8 % et 60,8 %.

### Le modèle sur Hugging Face

La dernière cellule du notebook apprend un GRU sur les 8 172 rounds hors test et le range dans `resultats_python/modele/` (Git ne suit pas ce dossier). Ce GRU est sur Hugging Face : [ArthurArctique/cs2_majors_gru](https://huggingface.co/ArthurArctique/cs2_majors_gru). On y trouve ses poids, la médiane, la moyenne et l'écart-type de ses 124 colonnes, ses réglages, et le code pour s'en servir sur un round.

Pour l'appliquer à d'autres fichiers, ouvrir [`inference.ipynb`](resultats_python/inference.ipynb). On lui donne un fichier, un dossier ou un motif, en `.parquet` ou en `.csv`, avec une ligne toutes les 5 s et les colonnes de la pipeline : les fichiers `par_match/` du jeu de Malek conviennent. Il charge le GRU depuis Hugging Face et range ses prédictions dans `resultats_python/predictions/` : pour chaque ligne, la probabilité que les T gagnent et celle de chaque site.

### À savoir

- Les pourcentages comptent des lignes : un round long pèse plus qu'un round court.
- Le test (20 % des rounds) n'a pas encore servi. Ses rounds sont tirés au hasard, donc leurs matchs sont aussi dans l'entraînement : son score sera un peu optimiste.
- « Le résultat » vient du notebook. Les autres chiffres viennent de la campagne du 18 décembre, lancée avec `gru_temporel/gru.ipynb` sur la branche `modele_Python`.

## 10. Résultats R

*Prédire un round de CS2 pendant qu'il se joue, avec une forêt aléatoire. Le code est dans [`Random_forest.R`](Random_forest.R).*

Toutes les 5 secondes d'un round, on prédit deux choses :

1. **qui va gagner le round**, les T ou les CT ;
2. **où la bombe sera posée** : sur A, sur B, ou pas du tout.

**Les données.** Les mêmes que pour le GRU : 233 matchs des six Majors de 2024 à 2026, 193 624 lignes, une toutes les 5 s (fichiers `par_match/`). Le script retire les noms des équipes et des AWPers, `T_gagne` (le vainqueur écrit autrement) et `avant_pose`, puis les lignes incomplètes.

**Le modèle.** Deux forêts aléatoires de 500 arbres (package `ranger`) : une pour le vainqueur, une pour le site. Chaque ligne est prédite seule, sans les secondes précédentes du round. La forêt du site n'apprend que sur les lignes d'avant la pose.

**La mesure.** 174 matchs (75 %) servent à l'entraînement, les 59 autres au test. Un match n'est jamais des deux côtés.

### Le résultat

| Bonnes réponses, sur les 59 matchs de test | Forêt | Sans modèle |
|---|---|---|
| Qui gagne, à chaque ligne (44 866 lignes) | **74,9 %** | 74,1 % : le camp qui a le plus de joueurs en vie gagne ; à nombre égal, le mieux équipé |
| Où la bombe sera posée, avant la pose (37 614 lignes) | **60,3 %** | 48,4 % : toujours « pas de pose » |

- **Pour le vainqueur, la forêt ne fait même pas 1 point de mieux que la règle.** Elle donne la même réponse qu'elle sur 85 % des lignes.
- **Pour le site, la forêt gagne 12 points.** Elle lit où sont les joueurs.

| | 0 s | 30 s | 60 s | 90 s | 120 s |
|---|---|---|---|---|---|
| Qui gagne : forêt | 62,8 % | 71,0 % | 76,8 % | 85,1 % | 93,3 % |
| Qui gagne : sans modèle | 64,0 % | 70,5 % | 76,0 % | 82,6 % | 88,5 % |
| Site : forêt | 45,9 % | 57,8 % | 65,4 % | 75,9 % | |
| Site : sans modèle | 47,3 % | 47,0 % | 47,9 % | 52,4 % | |

À 0 s, la forêt fait un peu moins bien que la règle. Plus le round avance, plus elle creuse l'écart.

### Les erreurs

| Qui gagne | prédit CT | prédit T | Bonnes réponses |
|---|---|---|---|
| CT | 16 297 | 5 112 | 76,1 % |
| T | 6 160 | 17 297 | 73,7 % |

| Site | prédit pas de pose | prédit A | prédit B | Bonnes réponses |
|---|---|---|---|---|
| pas de pose | 14 219 | 2 151 | 1 834 | 78,1 % |
| A | 5 506 | 4 631 | 724 | 42,6 % |
| B | 4 071 | 642 | 3 836 | 44,9 % |

La forêt confond rarement A et B (7 % des cas). Son erreur, c'est de répondre « pas de pose » une fois sur deux quand la bombe sera posée : tant que les T n'ont pas choisi leur site, rien ne les trahit.

### Ce qui compte pour la forêt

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

- **Qui gagne** : les dix disent la même chose, combien de joueurs sont en vie et ce qu'ils portent. C'est la règle « sans modèle », écrite de dix façons.
- **Site** : en tête, la position des T entre A et B (`orientation_T`), celle de la bombe (`orientation_bombe`) et le poids de chaque camp autour des sites (`indice_attaque_A`, `presence_A`, `presence_B`). Le rating des AWPers sur les rounds précédents compte aussi.

### Le réseau de neurones

Le script [`neural_net_temporel.R`](neural_net_temporel.R) (package `neuralnet`) n'a jamais tourné jusqu'au bout : trop lourd pour nos ordinateurs (129 504 lignes et 126 colonnes après l'encodage). Il n'a donc pas de résultat.

### L'ACP : pas concluante

On a aussi testé une analyse en composantes principales (ACP, avec `dudi.pca` du package ade4) pour résumer les données en quelques dimensions : ACP normée sur les 96 variables numériques et les 174 370 lignes complètes. Les tests n'ont pas été concluants : les premières dimensions expliquent trop peu de variance.

![Variance expliquée par les 10 premières dimensions de l'ACP](resultats_R/acp_variance.png)

- Les deux premières dimensions n'expliquent que 29,2 % de la variance, les trois premières 34,7 %. Un graphique en 2 ou 3 dimensions perd donc les deux tiers de l'information.
- Il faut 7 dimensions pour expliquer la moitié de la variance et 29 pour en expliquer 80 %. 20 valeurs propres sur 96 dépassent 1.
- Les trois premiers axes ont pourtant un sens, et on y retrouve ce que la forêt utilise : le 1er suit l'avancement du round (joueurs en vie et points de vie d'un côté, dégâts et kills cumulés de l'autre), le 2e le rapport de matériel entre T et CT, le 3e le choix entre A et B.

L'information est éparpillée entre beaucoup de variables : la forêt reçoit donc toutes les variables plutôt que quelques dimensions de l'ACP. Le code est dans la partie ACP d'`analyse_cs2.R`, sur la branche `rendu`.

### La normalisation

Les variables n'ont pas la même unité : l'argent varie de plusieurs milliers de dollars (écart-type proche de 10 000 $), un nombre de kills de quelques unités, un indice entre -1 et 1. Chaque étape le gère à sa façon.

| Où | Ce qui est fait | Pourquoi |
|---|---|---|
| Variables de la pipeline | rapports en logarithme (`avantage_materiel`, `log_ratio_equip`), indices entre -1 et 1 (`orientation_T`, `indice_attaque_A`), distances en secondes de trajet | comparer T et CT, ou A et B, quels que soient le budget et la carte |
| ACP | normée : `dudi.pca` centre et réduit chaque variable (son réglage par défaut) | sans elle, la 1re dimension (34 % de la variance) n'est que l'argent et l'équipement des CT |
| Forêt aléatoire | rien | un arbre coupe sur des seuils : changer l'échelle d'une variable ne change pas ses coupures |
| GRU (section 9 du README) | une case vide prend la médiane de sa colonne, puis chaque colonne devient (valeur - moyenne) / écart-type, calculés sur les rounds d'entraînement | un réseau de neurones apprend mal sur des échelles si différentes |
| Réseau de neurones R | rien : la recette ne fait que l'encodage one-hot | il aurait fallu centrer et réduire les variables (`step_normalize()`) |

### Refaire le calcul

Lancer `Random_forest.R` depuis la racine du dépôt : il lit les fichiers `.parquet` de `temporel/sortie/5s/par_match/` (fabriqués par la branche `pipeline`, Git ne les suit pas), ou d'un dossier `par_match/` posé à côté du script. Il faut R avec arrow, dplyr et ranger : 2 min 30 environ.

### À savoir

- Les pourcentages comptent des lignes : un round long pèse plus qu'un round court.
- Les lignes incomplètes retirées (19 254, soit 10 %) sont surtout celles des pistol rounds (rounds 1 et 13) : sans round précédent dans le camp, leurs colonnes `_prec` sont vides. La forêt ne prédit donc pas les pistol rounds.
- L'erreur « out-of-bag » de ranger (97,5 % de bonnes réponses sur le vainqueur) ne vaut rien ici : les lignes d'un même round se ressemblent et ont le même vainqueur, chaque arbre a vu les voisines. Seul le test sur des matchs jamais vus compte.
- Sous Windows, R ne lit pas un fichier dont le chemin complet dépasse 260 caractères, et le script le saute sans prévenir. Avec le dépôt dans un dossier trop profond, la forêt n'a vu que 174 matchs sur 233 (73,9 % et 60,5 %). Vérifier que `length(unique(cs2_matches$match))` vaut 233.
- Le GRU de la section 9 n'est pas mesuré de la même façon (validation croisée sur 10 paquets de matchs, 8 172 rounds) : les chiffres sont proches mais ne se comparent pas au dixième près.
