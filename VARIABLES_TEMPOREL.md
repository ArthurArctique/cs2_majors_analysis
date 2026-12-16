# Variables temporelles : une ligne = une seconde de round

[calculs_temporel.py](calculs_temporel.py) et [pipeline_temporel.py](pipeline_temporel.py) produisent une table séquentielle (Parquet + CSV) à raison d'une ligne toutes les `pas` secondes (1 s par défaut, de la fin du freeze time `seconde = 0` jusqu'à `end_tick`).

**La règle anti-fuite.** À l'instant `seconde`, aucune variable explicative n'utilise d'événement postérieur à cet instant :
- Les variables d'état instantané décrivent uniquement ce qui est déjà observé à `seconde`.
- Les bilans qui nécessitent la fin du round (dégâts moyens par round, note de l'AWPer, taux d'entry kill, préférence de site) sont calculés uniquement sur les **rounds précédents** (`_prec`, `shift(1)`).
- Les variables inter-matchs (`defaite_vs_eco_*`, `awper_comp_*`) sont calculées uniquement sur les **autres matchs** du jeu `train`, à l'échelle du round (pour ne pas sur-pondérer les rounds longs).

`*` désigne deux colonnes : `_T` pour l'équipe qui joue T dans ce round, `_CT` pour l'autre.

---

## 1. Repères, cibles et masques (14 colonnes)

| Variable | Rôle | Définition |
|---|---|---|
| `match` | Repère | Nom du match (identique pour toutes ses cartes ; ne jamais séparer entre train et test) |
| `major` | Repère | Major d'origine (`copenhague_2024`, ..., `singapour_2026`) |
| `jeu` | Repère | `train` ou `test`, selon le réglage `TEST` |
| `carte` | Entrée possible | Nom de la map (`de_dust2`, `de_mirage`...) |
| `round` | Repère | Numéro du round dans la carte (à partir de 1, hors knife round) |
| `seconde` | Temps / repère | Secondes écoulées depuis la fin du freeze time (`0`, `1`, `2`...) |
| `equipe_T`, `equipe_CT` | Repère | Équipe qui joue chaque camp (à retirer avant d'entraîner) |
| `awper_T`, `awper_CT` | Repère | Joueur le plus souvent équipé d'une AWP en début de round (à retirer avant d'entraîner) |
| `vainqueur` | **Cible** | Camp qui gagne le round : `T` ou `CT` |
| `T_gagne` | **Cible (binaire)** | `1` si `vainqueur == 'T'`, sinon `0` |
| `site` | **Cible** | Site de pose final du round : `0` = pas de pose, `1` = A, `2` = B |
| `avant_pose` | **Masque** | `1` tant que la bombe n'est pas encore posée à cette seconde, `0` à partir de la pose (à utiliser uniquement comme masque d'entraînement pour la tête `site`, jamais en entrée du modèle) |

---

## 2. Temps et bombe à la seconde `t` (6 colonnes)

| Variable | Définition |
|---|---|
| `bombe_posee` | `1` si la bombe a déjà été posée à `t` (`<= t`), sinon `0` |
| `temps_depuis_pose` | Secondes écoulées depuis la pose (`0.0` avant la pose) |
| `temps_restant` | Temps théorique restant avant expiration : `115 - seconde` avant la pose, `40 - temps_depuis_pose` après la pose (borné à `0`) |
| `orientation_bombe` | Position relative de la bombe sur l'axe des sites : `(t_B - t_A) / (t_A + t_B)`, de `-1` (site B) à `+1` (site A). Lue sur la pose si posée, sinon sur le porteur vivant, sinon au dernier `drop <= t` |
| `dist_bombe_site` | Temps de trajet (s) à pied entre la bombe et le site le plus proche (`0.0` une fois posée) |
| `en_desamorcage` | `1` si au moins un CT vivant est en train de désamorcer à `t`, sinon `0` |

---

## 3. État des joueurs vivants à la seconde `t` (30 colonnes)

| Variable | Définition |
|---|---|
| `vivants_T`, `vivants_CT` | Nombre de joueurs en vie (`0` à `5`) |
| `avantage_numerique` | `vivants_T - vivants_CT` |
| `pv_T`, `pv_CT` | Somme des points de vie des joueurs vivants (`0` à `500`) |
| `armure_vivants_*` | Somme des points d'armure des vivants |
| `casques_vivants_*` | Nombre de casques parmi les vivants |
| `kits_vivants_CT` | Nombre de kits de désamorçage parmi les CT vivants |
| `armes_principales_*` | Nombre de joueurs vivants ayant une arme principale |
| `awp_vivants_*` | Nombre d'AWP encore en jeu chez les vivants |
| `equip_vivants_*` | Valeur totale de l'équipement des joueurs vivants ($) |
| `avantage_materiel` | `ln((M_T + 500) / (M_CT + 500))`, où `M` est la somme sur les vivants de `equipment_value × health / 100` |
| `util_restant_*` | Nombre total de grenades restantes en main chez les vivants (`flash + smoke + he + molotov/inc`) |
| `aveugles_*` | Nombre de joueurs vivants actuellement aveuglés |
| `T_en_moitie_CT` | Nombre de T vivants dans la moitié de carte atteinte plus vite par les CT depuis le spawn |
| `orientation_T`, `orientation_CT` | Moyenne sur les vivants de `(t_B - t_A) / (t_A + t_B)` (`+1` sur A, `-1` sur B) |
| `presence_A`, `presence_B` | Présence pondérée par la vie autour du site : `sum(signe × (vie / 100) × exp(-½ × (t_site / 3)²))` (`+` pour T, `-` pour CT) |
| `dispersion_T`, `dispersion_CT` | Distance euclidienne moyenne des vivants au barycentre de leur équipe (`0` si moins de 2 vivants) |
| `vitesse_T` | Vitesse moyenne des T vivants à `t` |
| `part_marche_T` | Proportion de T vivants en train de marcher silencieusement (`is_walking`) à `t` |

---

## 4. Événements du round cumulés ou actifs jusqu'à `t` (11 colonnes)

| Variable | Définition |
|---|---|
| `degats_cumules_*` | Dégâts adverses réels infligés depuis le début du round jusqu'à `t` (plafonnés à la vie restante avant le coup) |
| `kills_cumules_*` | Kills adverses réalisés depuis le début du round jusqu'à `t` |
| `calme_depuis` | Secondes écoulées depuis le dernier dégât adverse du round (vaut `seconde` s'il n'y a pas encore eu de dégât) |
| `fumees_actives_A`, `fumees_actives_B` | Poids des smokes T actives à `t` (`start_tick <= t < end_tick`) autour de chaque site : `sum(exp(-½ × (t_site / 3)²))` |
| `feux_actifs_A`, `feux_actifs_B` | Poids des molotovs/incendiaires actifs à `t` autour de chaque site |
| `pression_grenades_T` | Somme cumulée, sur les grenades T déjà éclatées (`<= t`), de `proximite_A - proximite_B` |
| `indice_attaque_A` | Moyenne de 4 signaux dans `[-1, +1]` : `orientation_T`, `orientation_bombe`, `tanh(presence_A - presence_B)`, `tanh(pression_grenades_T)` |

---

## 5. Contexte début de round, historique `_prec` et inter-matchs (19 colonnes)

### Début du round et historique du match (`shift(1)`)
| Variable | Définition |
|---|---|
| `type_achat_*` | Niveau économique en début de round (`pistol`, `full_eco`, `eco`, `force`, `buy`, `full_buy`) |
| `valeur_equip_debut_*` | Valeur de l'équipement de l'équipe à la fin du freeze time ($) |
| `argent_debut_*` | Argent restant à la fin du freeze time ($) |
| `log_ratio_equip` | `ln((valeur_equip_debut_T + 1 000) / (valeur_equip_debut_CT + 1 000))` |
| `ecart_score` | Score T − score CT avant le round |
| `momentum_T` | Moyenne exponentielle des résultats récents de l'équipe T (`+1` / `-1`, α = 0,3) |
| `preference_A_T` | `(poses_A + 1) / (poses_A + poses_B + 2)` sur les rounds T précédents de l'équipe |
| `entry_T_prec` | Part des rounds précédents de la mi-temps où l'équipe T a fait le premier kill |
| `adr_T_prec`, `adr_CT_prec` | Dégâts moyens par joueur et par round sur les rounds précédents |
| `rating_awp_T_prec`, `rating_awp_CT_prec` | Rating 3.0 approché de l'AWPer sur les rounds précédents du match |

### Inter-matchs (calculés sur les autres matchs de `train` uniquement)
| Variable | Définition |
|---|---|
| `defaite_vs_eco_*` | Part des rounds perdus contre un adversaire en `full_eco` ou `eco` sur les autres matchs de `train` |
| `awper_comp_*` | Écart en % entre `rating_awp_*_prec` et le rating de cet AWPer contre le top 10 Valve sur ses autres matchs de `train` |

*(Au total : 80 colonnes. Les colonnes `_prec` sont vides au premier round ; `defaite_vs_eco_*` et `awper_comp_*` sont vides s'il n'y a qu'un seul match ou aucun historique dans `train`.)*

---

## 6. Règles d'utilisation (PyTorch GRU et R)

1. **Séparer par match entier** (`match`, ou colonne `jeu == 'train'` / `'test'`), jamais par seconde ni par round au hasard.
2. **Imputation sans fuite** : calculer les moyennes/médianes des colonnes `_prec` et inter-matchs sur `train` uniquement, puis imputer `train` et `test` avec ces moyennes.
3. **Masque pour `site`** : n'évaluer la perte et la précision de `site` que sur les secondes avec `avant_pose == 1` (et **ne jamais donner `avant_pose` ni `site` en entrée** du modèle).
4. **Comparaison avec R (`glmnet`, `randomForest`, `gbm`)** :
   - Ne pas utiliser l'erreur OOB de `randomForest` sur les lignes secondes (car les secondes d'un même round sont fortement corrélées).
   - Si vous créez des colonnes de passé (`lag()` sur `pv_T`, `orientation_T`, etc.), faites-le sur la table 1 s **avant** de filtrer `seconde % 10 == 0`.
