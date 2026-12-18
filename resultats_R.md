# Résultats R : forêt aléatoire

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
- Le GRU de la section 9 du README n'est pas mesuré de la même façon (validation croisée sur 10 paquets de matchs, 8 172 rounds) : les chiffres sont proches mais ne se comparent pas au dixième près.
