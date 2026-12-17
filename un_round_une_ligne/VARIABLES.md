# Variables conservées : une ligne = un round (début du round)

[calculs_rounds.py](calculs_rounds.py) et le notebook [02_dem_vers_csv.ipynb](02_dem_vers_csv.ipynb) calculent ces colonnes à partir d'un `.dem` via `awpy` 3.5.0.

**La règle.** Une ligne ne contient que ce que l'on sait **au début du round, à la fin du freeze time ($t = 0\text{ s}$)**. Les grenades, les kills, les dégâts ou l'argent gagné du round entier ne se connaissent qu'à la fin : on les mesure donc uniquement sur les rounds précédents.

| Fin du nom | Ce qui est mesuré |
|---|---|
| `_prec` | Les rounds précédents de la même équipe, sur cette carte (dans ce match), quel que soit son camp |
| rien | Le round en cours, à la fin du freeze time (ou le contexte connu avant le départ du round) |

`*` veut dire deux colonnes : `_T` pour l'équipe qui joue T dans ce round, `_CT` pour l'autre.

Une case est vide quand l'équipe n'a pas encore d'historique (premiers rounds), ou lorsqu'une variable inter-matchs (`defaite_vs_eco_*`, `awper_comp_*`) ne dispose pas encore d'autres matchs dans le jeu d'entraînement.

---

## Pourquoi le début du round (et pas 30 s) ?

Une version précédente incluait 13 variables `_30s` mesurées 30 secondes après la fin du freeze time (positions, PV, bombe, fumées et grenades en cours de round). **Ces colonnes `_30s` ont été retirées** afin que le jeu de données serve strictement à prédire **dès le début du round** (fin du freeze time), sans aucune information issue du déroulement du round en cours et sans valeurs manquantes sur les rounds courts (terminés ou posés avant 30 s).

**Conséquence sur les deux cibles :**
- **`vainqueur` (`T` / `CT`)** : la prédiction dès le début du round reste bien alimentée par l'économie, l'équipement acheté, la carte, l'écart de score, le momentum et l'historique `_prec`.
- **`site` (`0` = pas de pose, `1` = A, `2` = B)** : prédire le site de pose **avant que les joueurs ne bougent** est structurellement beaucoup plus difficile, car aucun déplacement, contrôle territorial ni grenade du round en cours n'est encore observé. Au début du round, le modèle ne dispose pour le site que de la carte, de `preference_A_T` (tendance des rounds précédents de l'équipe T) et du contexte économique/historique.

---

## 1. Les idées du groupe

### À prédire

| Variable | Définition |
|---|---|
| `vainqueur` | Camp qui gagne le round : `T` ou `CT` |
| `site` | Site où la bombe est posée : `0` = pas de pose, `1` = A, `2` = B |

Quand on prédit l'une, l'autre ne doit pas servir d'entrée.

### Contexte

| Variable | Définition |
|---|---|
| `carte` | Map du round |
| `equipe_T`, `equipe_CT` | Équipe qui joue chaque camp. Sert de repère, pas d'entrée du modèle |

### Économie

| Variable | Définition |
|---|---|
| `type_achat_*` | Type d'économie, en six niveaux (tableau suivant) |
| `depense_*` | Argent dépensé pendant l'achat ($) |
| `gain_*_prec` | Argent gagné par round, en moyenne ($) |
| `defaite_vs_eco_*` | Idée d'Arthur. Part des rounds perdus contre un adversaire en `full_eco` ou `eco`, sur les autres matchs de l'équipe dans le jeu d'entraînement |

| `type_achat` | Valeur de l'équipement de l'équipe |
|---|---|
| `pistol` | Premier round de chaque mi-temps (rounds 1 et 13) |
| `full_eco` | Moins de 5 000 $ |
| `eco` | De 5 000 à 10 000 $ |
| `force` | De 10 000 à 20 000 $ |
| `buy` | 20 000 $ ou plus, sans AWP |
| `full_buy` | 20 000 $ ou plus, avec au moins une AWP |

### Grenades

| Variable | Définition |
|---|---|
| `grenades_*_prec` | Grenades lancées par round, tous types |
| `flash_*_prec`, `smoke_*_prec`, `he_*_prec`, `molotov_*_prec` | Le même compte par type (les incendiaires des CT comptent comme molotovs) |
| `kills_utilitaires_*_prec` | Kills faits avec une grenade ou un feu, par round |
| `aveuglements_*_prec` | Adversaires aveuglés par round |
| `duree_aveuglement_*_prec` | Durée moyenne d'un aveuglement (s) |
| `temps_aveugle_*_prec` | Temps total que l'équipe passe aveuglée, par round (s), flashs alliées comprises |
| `molotov_rate_*_prec` | Part des molotovs ratés : jamais allumés, ou feu hors de la carte |
| `smoke_ratee_*_prec` | Part des smokes ratées : hors de la carte, ou trop hautes pour toucher le sol (plus de 84 unités). Trois smokes ou plus au même point : c'est voulu, donc pas raté |
| `flash_ratee_*_prec` | Part des flashs ratées : un ennemi à moins de 1 000 unités, mais personne d'aveuglé plus de 1 s. Calculée sur les flashs qui avaient un ennemi à cette distance |
| `flash_zone_tenue_*_prec` | Part des flashs qui éclatent dans une zone déjà contrôlée par l'équipe |

**Hors de la carte** : à plus de 100 unités de toute zone où l'on peut marcher. Les dimensions de chaque map viennent du maillage d'awpy (`NavMesh`).

### Duels et HP

| Variable | Définition |
|---|---|
| `entry_*_prec` | Part des rounds où l'équipe fait le premier kill, dans la mi-temps en cours. Les deux camps font ensemble 1 : n'en garder qu'un dans un modèle linéaire |
| `entry_vengee_*_prec` | Part de ses entry kills qui sont vengés (le tueur meurt dans les 5 s environ) |
| `hp_avant_fin_*_prec` | HP de l'équipe 30 s avant la fin des rounds précédents, en moyenne. Les rounds où elle a save (perdus avec au moins un survivant) ne comptent pas |

### AWPer

| Variable | Définition |
|---|---|
| `rating_awp_*_prec` | Rating 3.0 approché de l'AWPer depuis le début du match |
| `awper_comp_*` | Écart en % entre ce rating et celui qu'il a contre des équipes du top 10, sur ses autres matchs du jeu d'entraînement |

- **AWPer** : le joueur qui a le plus souvent une AWP à la fin du freeze time. Son nom est dans `awper_T` et `awper_CT`.
- **Rating** : HLTV ne publie pas la formule du 3.0. Le notebook reprend celle du projet [cs2-stats](https://github.com/SamGu-NRX/cs2-stats), à 0,11 près en moyenne sur la démo de test.
- **Top 10** : dernier [classement de Valve](https://github.com/ValveSoftware/counter-strike_regional_standings) avant chaque Major, dans [top10_valve.csv](../commun/top10_valve.csv). Il n'existe pas pour Copenhague 2024.

### Contrôle de la carte

| Variable | Définition |
|---|---|
| `zone_T_prec` | Part de la seconde moitié de la carte (côté CT) que l'équipe T tient d'habitude, de 0 à 1 |

**Comment la créer :**

1. **Découper la carte.** awpy fournit pour chaque map un maillage (`NavMesh`) : toutes les petites aires où l'on peut marcher, leur surface, et le temps de trajet de l'une à l'autre.
2. **Trouver les deux départs.** C'est la position médiane des T, et celle des CT, à la fin du freeze time.
3. **Délimiter la seconde moitié.** On garde les aires que les CT atteignent avant les T en partant de là. Sur Dust2, elles font 55 % de la surface et contiennent les deux sites.
4. **Voir qui tient chaque aire.** Toutes les 5 s, `map_control_at(demo, tick, method='reachability')` compare les trajets de tous les joueurs vivants. Une aire est aux T si l'un d'eux peut y arriver avec au moins 200 unités d'avance sur tous les CT. Une aire disputée ne compte pas, et un feu bloque le passage.
5. **Résumer le round.** Surface des aires tenues par les T, divisée par la surface de la seconde moitié, en moyenne sur tous les relevés du round.
6. **Passer aux rounds précédents.** Moyenne de cette part sur les rounds que l'équipe a déjà joués côté T.

Exemple sur MOUZ – Spirit : Spirit tient 0,269 de la seconde moitié au round 1 et 0,116 au round 2. Au round 3, `zone_T_prec` vaut donc (0,269 + 0,116) / 2 = 0,192.

Limite : sur Nuke et Train, la seconde moitié ne contient qu'une partie du site A (65 % et 58 % de sa surface).

---

## 2. Les variables sans recodage

Elles sont lues telles quelles dans `demo.snapshots`, à la fin du freeze time. Il suffit d'additionner les 5 joueurs de chaque camp.

| Variable | Colonne d'awpy | Sens |
|---|---|---|
| `valeur_equip_*` | `equipment_value` | Valeur totale de l'équipement ($) |
| `argent_*` | `money` | Argent non dépensé ($) |
| `equip_debut_*` | `equipment_value_round_start` | Valeur de l'équipement avant les achats ($) |
| `armure_*` | `armor` | Points d'armure (0 à 500) |
| `casques_*` | `has_helmet` | Casques (0 à 5) |
| `kits_CT` | `has_defuser` | Kits de désamorçage (0 à 5) |
| `armes_principales_*` | `primary_weapon` | Joueurs avec une arme principale (0 à 5) |
| `awp_*` | `primary_weapon` | AWP (0 à 5) |
| `flash_en_main_*` | `flashbangs` | Flashs en main |
| `smoke_en_main_*` | `smoke_grenades` | Smokes en main |
| `he_en_main_*` | `he_grenades` | HE en main |
| `molotov_en_main_*` | `fire_grenades` | Molotovs et incendiaires en main |

`buy_type` n'est pas dans la liste : `type_achat` (partie 1) le remplace.

Repères à retirer avant d'entraîner un modèle : `match`, `major`, `jeu`, `round`, `equipe_*`, `awper_*`.

---

## 3. Indicateurs complémentaires connus avant le round

| Variable | Calcul |
|---|---|
| `ecart_score` | Score de l'équipe T − score de l'équipe CT |
| `momentum_T` | Moyenne exponentielle des résultats de l'équipe T (+1 gagné, −1 perdu) où les derniers rounds pèsent le plus (α = 0,3 ; poids 1 ; 0,7 ; 0,49…) |
| `preference_A_T` | (poses en A + 1) / (poses + 2) sur les rounds T précédents de l'équipe ; 0,5 sans historique |
| `adr_*_prec` | Dégâts par joueur et par round sur les rounds précédents |
| `log_ratio_equip` | ln((`valeur_equip_T` + 1 000) / (`valeur_equip_CT` + 1 000)) |
