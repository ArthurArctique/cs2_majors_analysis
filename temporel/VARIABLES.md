# Données temporelles : une ligne toutes les 5 secondes

Ce document explique comment fonctionne la temporalité, comment les données ont été faites, quelles variables ont été ajoutées et lesquelles ont été recodées. Les autres colonnes sont à la fin.

Le code est dans [calculs_temporel.py](calculs_temporel.py). Pour lancer la pipeline : [pipeline_temporel.ipynb](pipeline_temporel.ipynb).

## 1. En bref

- **Un CSV par match** : `match_001.csv`, `match_002.csv`... Toutes les cartes du match sont dedans.
- **Une ligne = 5 secondes** d'un round, avec 114 colonnes.
- **À prédire** : `vainqueur` (`T` ou `CT`) et `site` (`0` : pas de pose, `1` : A, `2` : B).
- **Équipes anonymisées** : `equipe_1` et `equipe_2`.

| | |
|---|---|
| Matchs | 201 |
| Cartes | 387 |
| Rounds | 8 393 |
| Lignes | 159 131 (19 par round en moyenne) |
| Victoires des T | 48 % des rounds |
| Site de pose | aucun 47 %, A 27 %, B 26 % |

## 2. Comment fonctionne la temporalité

**Le départ.** `seconde = 0` est la fin du freeze time, quand les joueurs peuvent bouger. Les lignes suivantes sont à 5, 10, 15 s... jusqu'à la fin du round.

**La règle.** Une ligne ne contient que ce que l'on sait déjà à cette seconde. Rien de ce qui se passe après n'y apparaît, à part les deux réponses à prédire.

**Quatre sortes de colonnes :**

| Sorte | Exemples | Pendant le round |
|---|---|---|
| Photo de l'instant | `vivants_T`, `orientation_T`, `bombe_au_sol` | change à chaque ligne |
| Récent | `degats_recents_T` (5 s), `approche_A_T` (5 s), `rotation_CT` (10 s) | change à chaque ligne |
| Total depuis le début du round | `kills_cumules_T`, `flash_lancees_T` | ne peut que monter, repart de 0 au round suivant |
| Connu avant le round | `type_achat_T`, `ecart_score`, `adr_T_prec` | la même valeur sur toutes les lignes |

**Exemple**, un vrai round (`match_050`, carte 3, round 17, sur Anubis) :

| `seconde` | `vivants_T` | `vivants_CT` | `orientation_T` | `degats_recents_T` | `kills_cumules_T` | `type_achat_T` | `bombe_posee` | `avant_pose` | `site` | `vainqueur` |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 5 | 5 | -0,18 | 0 | 0 | buy | 0 | 1 | 1 | T |
| 5 | 5 | 5 | -0,08 | 0 | 0 | buy | 0 | 1 | 1 | T |
| 10 | 5 | 5 | 0,0 | 0 | 0 | buy | 0 | 1 | 1 | T |
| 15 | 5 | 5 | 0,07 | 0 | 0 | buy | 0 | 1 | 1 | T |
| 20 | 5 | 5 | 0,14 | 0 | 0 | buy | 0 | 1 | 1 | T |
| 25 | 5 | 5 | 0,22 | 0 | 0 | buy | 0 | 1 | 1 | T |
| 30 | 5 | 5 | 0,42 | 0 | 0 | buy | 0 | 1 | 1 | T |
| 35 | 5 | 5 | 0,46 | 84 | 0 | buy | 0 | 1 | 1 | T |
| 40 | 4 | 4 | 0,7 | 40 | 1 | buy | 0 | 1 | 1 | T |
| 45 | 4 | 2 | 0,77 | 176 | 3 | buy | 0 | 1 | 1 | T |
| 50 | 4 | 2 | 0,72 | 0 | 3 | buy | 1 | 0 | 1 | T |
| 55 | 3 | 1 | 0,65 | 100 | 4 | buy | 1 | 0 | 1 | T |

Les T avancent vers A : `orientation_T` passe de -0,18 à 0,77. À 45 s, ils ont fait trois kills, dont deux dans les 5 dernières secondes. À 50 s, la bombe est posée et `avant_pose` passe à 0. `type_achat_T`, `site` et `vainqueur` gardent la même valeur du début à la fin.

**Les réponses sont répétées sur toutes les lignes du round.** À chaque ligne, la question est la même : avec ce que l'on sait maintenant, qui va gagner, et où la bombe sera-t-elle posée ?

**`avant_pose`** vaut 1 tant que la bombe n'est pas posée. Après la pose, `bombe_posee` et `orientation_bombe` donnent la réponse pour `site` : ces lignes ne servent donc ni à entraîner ni à évaluer `site`. Elles servent pour `vainqueur`.

**D'un round à l'autre.** La mémoire des rounds précédents est dans les colonnes connues avant le round : score, `momentum_T`, `preference_A_T` et toutes celles en `_prec`.

**Pour le GRU**, une séquence = un round, c'est-à-dire les lignes de même `match`, `numero_carte` et `round`, dans l'ordre de `seconde`. **Pour un modèle simple**, chaque ligne est un exemple à part : les colonnes « récent » et « total » lui donnent un peu de passé.

## 3. Comment les données ont été faites

1. **Les démos** viennent de trois jeux Kaggle : [projet-st11-stage3](https://www.kaggle.com/datasets/malekbennabi/projet-st11-stage3) (le stage 3 de cinq Majors, 33 matchs chacun), [projet-st11](https://www.kaggle.com/datasets/malekbennabi/projet-st11) (leurs playoffs, 7 matchs chacun) et [cs2-exemple](https://www.kaggle.com/datasets/malekbennabi/cs2-exemple) (une carte de Singapour 2026). La pipeline télécharge un match, calcule sa table, efface les démos et passe au suivant.
2. **Les rounds** : pour chacun, le début, la fin, le vainqueur et le site de pose. Les rounds au couteau ne comptent pas. Une carte enregistrée en deux fichiers, ou relancée par le serveur en plein match, est recollée.
3. **La grille** : une ligne toutes les 5 s de chaque round. À cet instant, on lit la position, la vie et l'équipement des dix joueurs, et l'endroit où est la bombe. S'il manque dans l'enregistrement, on prend le précédent, 1/64 s plus tôt.
4. **Les distances** : elles sont en secondes de trajet à pied, et non à vol d'oiseau. awpy découpe chaque carte en petites aires où l'on peut marcher et donne le temps pour aller de chacune au centre des sites A et B.
5. **Les événements** (dégâts, kills, grenades, aveuglements) sont additionnés du début du round jusqu'à chaque ligne.
6. **L'anonymat** : le match devient un numéro. `equipe_1` est l'équipe qui commence côté T sur la première carte, et elle garde ce nom sur toutes les cartes du match. Aucun nom de joueur n'est dans les CSV. La correspondance entre les numéros et les vrais matchs reste dans `sortie/5s/correspondance.csv`, sur l'ordinateur qui a fait les calculs.
7. **Entraînement et test** : par défaut, tous les matchs sont exportés ensemble (`jeu` vaut `train` partout) afin de faire le découpage plus tard lors de la modélisation ; l'option `--test` permet de marquer certains matchs en `test` si besoin.

**Contrôles.** Les 387 cartes ont un score final valide, et les matchs des cinq Majors ont tous leur score officiel. Seule exception : `match_192` n'a que sa deuxième carte, car awpy ne sait pas lire la démo de la première. Les totaux ne font que monter, et ce qui est connu avant le round ne change pas pendant le round. 34 colonnes ont été recomptées à part sur 40 lignes tirées au hasard, sans différence. Enfin, quand on efface d'une démo tout ce qui se passe après une ligne, cette ligne ne change pas, à part ses réponses et l'AWPer (voir la section 7).

## 4. Les variables ajoutées

`*` veut dire deux colonnes : `_T` pour l'équipe qui joue T dans ce round, `_CT` pour l'autre.

### Où vont les T, et que font les CT

| Variable | Définition |
|---|---|
| `pres_A_*`, `pres_B_*` | Joueurs en vie à moins de 5 s de trajet du site |
| `approche_A_T`, `approche_B_T` | Temps de trajet vers le site gagné par les T depuis 5 s, en moyenne (s). Positif : ils s'en approchent |
| `rotation_CT` | Ce que `orientation_CT` a changé en 10 s. Positif : les CT partent vers A, négatif : vers B |
| `zone_T` | Part de la moitié CT de la carte que les T atteindraient avant tout CT, de 0 à 1. C'est le calcul de `zone_T_prec` ([détail](../un_round_une_ligne/VARIABLES.md#contrôle-de-la-carte)), fait à cet instant |
| `bombe_au_sol` | `1` si la bombe n'est ni portée ni posée |
| `pres_bombe_*` | Joueurs en vie à moins de 1 000 unités de la bombe, soit environ 4 s de course. Le porteur compte |

### Qui prend l'avantage

| Variable | Définition |
|---|---|
| `premier_kill` | Le premier kill du round : `1` s'il est pour les T, `-1` pour les CT, `0` s'il n'y en a pas encore |
| `premier_kill_venge` | `1` dès que l'auteur du premier kill est tué à son tour, dans les 5 s environ |
| `kills_recents_*`, `degats_recents_*` | Kills et dégâts des 5 dernières secondes |
| `trades_*` | Kills qui vengent un coéquipier tué moins de 5 s avant environ, depuis le début du round |
| `kills_utilitaires_*` | Kills faits avec une grenade ou un feu, depuis le début du round |
| `niveau_equip_*` | La même échelle que `type_achat`, recalculée à chaque ligne avec l'équipement des joueurs encore en vie |
| `rounds_manquants_*` | Rounds qu'il manque à l'équipe pour gagner la carte, prolongations comprises |

### Les grenades, au fil du round

| Variable | Définition |
|---|---|
| `flash_lancees_*`, `smoke_lancees_*`, `he_lancees_*`, `molotov_lances_*` | Grenades lancées depuis le début du round. Les incendiaires des CT comptent comme molotovs |
| `aveuglements_*` | Adversaires aveuglés par l'équipe depuis le début du round |

`numero_carte` est aussi nouvelle : le CSV contient tout le match, il faut savoir de quelle carte vient la ligne.

## 5. Les variables recodées

| Colonne | Ce que donne awpy | Ce que l'on calcule |
|---|---|---|
| `type_achat_*` | `buy_type`, quatre niveaux | Six niveaux, avec les mêmes critères que la version « un round = une ligne » (tableau suivant). C'est la même fonction qui sert aux deux |
| `degats_*`, `adr_*_prec` | Les dégâts de l'arme, même au-delà de la vie qui restait | Les dégâts réels : au plus la vie qui restait à la victime |
| `aveugles_*` | Un indicateur qui reste toujours à « non » | Les joueurs encore aveuglés, d'après l'heure et la durée de chaque aveuglement |
| `vitesse_T` | Une vitesse absente des démos de 2024 et d'Austin 2025 | La distance parcourue pendant la dernière seconde |
| `round` | Les rounds joués après la dernière relance du serveur | Tous les rounds de la carte, numérotés depuis 1 |
| `site` | Une lettre, parfois vide | `0`, `1` ou `2`. Si la lettre manque, c'est le site le plus proche à pied de la bombe |

| `type_achat` | Valeur de l'équipement de l'équipe à la fin du freeze time |
|---|---|
| `pistol` | Premier round de chaque mi-temps (rounds 1 et 13) |
| `full_eco` | Moins de 5 000 $ |
| `eco` | De 5 000 à 10 000 $ |
| `force` | De 10 000 à 20 000 $ |
| `buy` | 20 000 $ ou plus, sans AWP |
| `full_buy` | 20 000 $ ou plus, avec au moins une AWP |

## 6. Les autres colonnes

### Repères, réponses et masque

| Colonne | Définition |
|---|---|
| `match` | Numéro du match, le même pour toutes ses cartes. Les playoffs vont de `match_167` à `match_201` |
| `major` | `copenhague_2024`, `shanghai_2024`, `austin_2025`, `budapest_2025`, `cologne_2026` ou `singapour_2026` |
| `jeu` | `train` ou `test` |
| `numero_carte` | 1 pour la première carte du match, puis 2, 3... |
| `carte` | Nom de la carte. Peut servir d'entrée |
| `round`, `seconde` | Numéro du round dans la carte, et secondes depuis la fin du freeze time. `seconde` peut servir d'entrée |
| `equipe_T`, `equipe_CT` | Qui joue chaque camp : `equipe_1` ou `equipe_2` |
| `vainqueur`, `T_gagne` | **À prédire** : le camp qui gagne le round, en lettres ou en 0/1 |
| `site` | **À prédire** : `0` pas de pose, `1` A, `2` B |
| `avant_pose` | `1` tant que la bombe n'est pas posée. Sert à choisir les lignes pour `site`, jamais d'entrée |

### Temps et bombe

| Colonne | Définition |
|---|---|
| `temps_restant` | Secondes avant la fin du temps : 115 s au départ, puis 40 s à partir de la pose |
| `bombe_posee`, `temps_depuis_pose` | La bombe est posée (0/1), et depuis combien de secondes |
| `orientation_bombe` | Où est la bombe entre les deux sites : `1` sur A, `-1` sur B, `0` à mi-chemin |
| `dist_bombe_site` | Temps de trajet entre la bombe et le site le plus proche (s), 0 une fois posée |
| `en_desamorcage` | `1` si un CT est en train de désamorcer |

### Joueurs en vie

| Colonne | Définition |
|---|---|
| `vivants_*`, `avantage_numerique` | Joueurs en vie, et différence T − CT |
| `pv_*`, `armure_vivants_*`, `casques_vivants_*`, `kits_vivants_CT` | Totaux des points de vie, de l'armure, des casques et des kits de désamorçage |
| `armes_principales_*`, `awp_vivants_*` | Joueurs avec une arme principale, et avec une AWP |
| `equip_vivants_*` | Valeur de leur équipement ($) |
| `avantage_materiel` | Équipement pondéré par la vie, T contre CT : ln((T + 500) / (CT + 500)) |
| `util_restant_*` | Grenades encore en main |

### Positions

| Colonne | Définition |
|---|---|
| `orientation_*` | Où est l'équipe entre les deux sites, en moyenne : `1` sur A, `-1` sur B |
| `presence_A`, `presence_B` | Poids des T moins poids des CT autour du site : proches et en bonne santé, ils comptent plus |
| `T_en_moitie_CT` | T en vie dans la moitié de la carte que les CT atteignent en premier depuis leur base |
| `dispersion_*` | Distance moyenne des joueurs au centre de leur équipe (unités) |
| `part_marche_T` | Part des T qui marchent sans bruit |

### Événements du round jusqu'ici

| Colonne | Définition |
|---|---|
| `kills_cumules_*`, `degats_cumules_*` | Totaux depuis le début du round |
| `calme_depuis` | Secondes depuis le dernier dégât entre adversaires, ou depuis le début du round s'il n'y en a pas eu |
| `fumees_actives_A`, `fumees_actives_B` | Fumées des T en place autour du site, plus fortes si elles sont proches |
| `feux_actifs_A`, `feux_actifs_B` | Feux en cours autour du site, des deux camps |
| `pression_grenades_T` | Grenades des T tombées près de A moins celles tombées près de B, depuis le début du round |
| `indice_attaque_A` | Moyenne de quatre signaux : position des T, position de la bombe, présence et grenades. `1` : tout indique A, `-1` : B |

### Avant le round

| Colonne | Définition |
|---|---|
| `valeur_equip_debut_*`, `argent_debut_*` | Valeur de l'équipement et argent restant à la fin du freeze time ($) |
| `log_ratio_equip` | ln((équipement T + 1 000) / (équipement CT + 1 000)) |
| `ecart_score` | Score de l'équipe T − score de l'équipe CT |
| `momentum_T` | Résultats récents de l'équipe T, de `-1` à `1`. Les derniers rounds pèsent le plus |
| `preference_A_T` | Part des poses en A dans les rounds T précédents de l'équipe, 0,5 sans historique |
| `entry_T_prec` | Part des rounds précédents de la mi-temps où l'équipe T a fait le premier kill |
| `adr_*_prec` | Dégâts par joueur et par round, sur les rounds précédents |
| `rating_awp_*_prec` | Rating 3.0 approché de l'AWPer, sur les rounds précédents |
| `defaite_vs_eco_*` | Part des rounds perdus contre un adversaire en `full_eco` ou `eco`, sur les autres matchs de `train` |
| `awper_comp_*` | Écart en % entre le rating de l'AWPer et celui qu'il a contre le top 10, sur ses autres matchs de `train` |

## 7. À respecter avec ces données

- **Séparer par match entier**, avec la colonne `jeu`. Deux lignes d'un même round se ressemblent trop : les mélanger entre entraînement et test fausserait les résultats.
- **Ne jamais donner en entrée** : `match`, `major`, `jeu`, `numero_carte`, `round`, `equipe_T`, `equipe_CT`, `vainqueur`, `T_gagne`, `site` et `avant_pose`.
- **Cases vides** : les colonnes en `_prec` et `momentum_T` n'ont pas de valeur au premier round d'une carte, et `entry_T_prec` au premier de chaque mi-temps. `defaite_vs_eco_*` et `awper_comp_*` sont vides quand l'équipe ou l'AWPer n'a pas d'autre match de `train`. Les remplir avec la moyenne calculée sur `train`.
- **Deux limites.** L'AWPer est le joueur qui a le plus souvent une AWP sur toute la carte : `rating_awp_*_prec` et `awper_comp_*` utilisent donc un choix connu seulement à la fin de la carte. Les temps de trajet viennent de la version actuelle des cartes, même pour les matchs de 2024.
