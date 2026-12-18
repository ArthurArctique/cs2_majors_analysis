# D'où viennent les données

Des démos des Majors de Counter-Strike 2 aux tables lues par `analyse_cs2.R`, en cinq étapes.

```
   HLTV                 Kaggle et              awpy                 Polars               les tables
démos .dem    ──►    Hugging Face     ──►   lecture des   ──►   calcul des     ──►   par_match/
(scraping)          (200 Go de démos)        démos              variables            tous_les_rounds.csv
```

## 1. Récupérer les démos

Chaque match professionnel est enregistré dans une démo (`.dem`) : tick par tick, la position, la vie, l'argent, les armes et les grenades des dix joueurs. HLTV, le site de référence de la scène pro, publie la démo de chaque match. On a récupéré par scraping celles du stage 3 et des playoffs de six Majors de CS2 : Copenhague 2024, Shanghai 2024, Austin 2025, Budapest 2025, Cologne 2026 et Singapour 2026.

## 2. Les stocker

Trop lourdes pour GitHub, les démos sont rangées en ligne :

| Où | Quoi | Taille |
|---|---|---|
| Kaggle, [projet-st11-stage3](https://www.kaggle.com/datasets/malekbennabi/projet-st11-stage3) | le stage 3 de cinq Majors, 304 démos | 137 Go |
| Kaggle, [projet-st11](https://www.kaggle.com/datasets/malekbennabi/projet-st11) | leurs playoffs, 94 démos | 44 Go |
| Hugging Face, [Malekbennabi3/CS2_MAJOR](https://huggingface.co/datasets/Malekbennabi3/CS2_MAJOR) | les 33 matchs de Singapour 2026 | 19 Go |

La pipeline télécharge un match à la fois, le traite, puis efface ses démos : 3 Go libres suffisent.

## 3. Lire les démos

La bibliothèque Python [awpy](https://github.com/pnxenopoulos/awpy) (version 3.5.0) transforme chaque démo en tables : rounds, kills, dégâts, grenades, bombe, et la position de chaque joueur à chaque tick. Une démo n'est gardée que si la carte est complète (13 rounds gagnés, ou 16, 19, 22 en prolongation). Une démo défectueuse sur Kaggle (Spirit contre Vitality, Budapest 2025) a été retéléchargée sur HLTV.

## 4. Calculer les variables

Deux pipelines Python résument ces tables avec [Polars](https://pola.rs) :

| | Un round = une ligne | Temporel |
|---|---|---|
| Une ligne | un round, vu à la fin du freeze time | 5 secondes d'un round |
| Ce qu'on y trouve | économie, équipement acheté, score, carte, statistiques des rounds précédents | en plus, à cet instant : joueurs en vie, équipement, positions, grenades, kills, bombe |
| Taille | 10 215 lignes, 84 colonnes | 193 624 lignes, 111 colonnes |
| Dans le dossier de rendu | `un_round_une_ligne/tous_les_rounds.csv` | `par_match/` (un fichier par match) |

Quelques variables demandent plus de travail : la distance de chaque joueur aux sites A et B, en secondes de trajet à pied grâce aux cartes de navigation d'awpy ; un rating 3.0 approché, car HLTV ne publie pas sa formule ; le classement mondial de Valve avant chaque Major.

## 5. Les précautions

- **Pas de triche** : une ligne ne contient que ce que l'on sait déjà à cet instant. Les statistiques d'équipe viennent des rounds précédents (colonnes `_prec`).
- **Pas de fuite entre entraînement et test** : on découpe par match, jamais par ligne.
- **Pas de noms** : les noms des équipes et des AWPers ne servent jamais d'entrée.

**Au total : 233 matchs, 469 cartes, 10 215 rounds.** Le code des pipelines est sur la branche `pipeline` du dépôt GitHub, et les tables sur Hugging Face.
