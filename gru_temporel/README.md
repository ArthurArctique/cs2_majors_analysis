# Le GRU sur les données temporelles

Prédire, toutes les 5 s, le camp qui va gagner le round et le site où la bombe sera posée.

Dans ce dossier :

- ce README : le GRU expliqué, de ses calculs aux pièges à éviter ;
- [MODELE_RETENU_ET_CAMPAGNE.md](MODELE_RETENU_ET_CAMPAGNE.md) : **quel modèle et quels paramètres ont été retenus** par la campagne GPU (`campagne_2026-12-18_14h14`), comment fonctionne le vote du Super-Ensemble et comment relancer un modèle unique ;
- [CONVERGENCE.md](CONVERGENCE.md) : bilan des premiers essais, architectures causales (`GRU`, `LSTM`, `Transformer`) et conception technique de la campagne GPU ;
- [gru.ipynb](gru.ipynb) : le notebook d'entraînement (`MODE = 'campagne_gpu'` ou `'essai_unique'`). On n'y modifie que la configuration (partie 2), puis on exécute tout ;
- [visualisation.ipynb](visualisation.ipynb) : les graphiques des essais enregistrés par gru.ipynb (apprentissage, seconde par seconde, calibration, matrices de confusion du vainqueur et du site, cartes, et bilan de la campagne GPU) ;
- plus bas, les [résultats du premier essai](#résultats-du-premier-essai).

Les données temporelles, une ligne toutes les 5 s, viennent de la branche `pipeline` : 10 215 rounds, des six Majors. Le test en garde 20 %, tirés au hasard avec la graine 42 ; la validation prend 20 matchs dans le reste, et `train` tout ce qui reste. Le notebook lit `temporel/sortie/5s/csv/tous_les_matchs.parquet`, à la racine du dépôt. Git ne suit pas ce fichier : il reste dans le dossier quand on change de branche.

## Le GRU : suivre un round ligne par ligne

Le GRU (*gated recurrent unit*) est un réseau de neurones qui a une mémoire. Il lit un round une ligne à la fois, toutes les 5 s. À chaque ligne, il donne deux prédictions : le camp qui va gagner et le site de pose.

**Par rapport au réseau du TP 6.** Avec `neuralnet`, chaque ligne du tableau est traitée seule. Le GRU reçoit une entrée de plus : ce qu'il a retenu des lignes d'avant.

```mermaid
flowchart TB
    L0["Ligne 0 s"] --> G0["GRU"]
    G0 --> P0["Prédictions à 0 s"]
    G0 -->|"mémoire"| G5["GRU"]
    L5["Ligne 5 s"] --> G5
    G5 --> P5["Prédictions à 5 s"]
    G5 -->|"mémoire"| G10["GRU"]
    L10["Ligne 10 s"] --> G10
    G10 --> P10["Prédictions à 10 s"]
```

À chaque ligne, le GRU combine la ligne et la mémoire, donne ses prédictions, puis passe la nouvelle mémoire à la ligne suivante. C'est toujours le même GRU, avec les mêmes poids : un round peut donc avoir 3 lignes ou 32.

---

### 1. Les entrées

**Une séquence = un round**, dans l'ordre des secondes : 19 lignes en moyenne, 32 au plus.

**Une ligne = 131 nombres.** Ils viennent de 103 colonnes du tableau, après trois transformations :

- les cinq colonnes de texte (`carte`, `type_achat_*`, `niveau_equip_*`) deviennent des colonnes de 0 et de 1 ;
- les cases vides prennent la moyenne de leur colonne ;
- chaque colonne est standardisée, (valeur − moyenne) / écart-type, pour que les dollars ne pèsent pas plus que les joueurs en vie.

Les moyennes et les écarts-types se calculent sur `train` seulement. Une colonne constante dans `train` est retirée.

**Jamais en entrée** : les réponses (`vainqueur`, `T_gagne`, `site`), `avant_pose` et les repères (match, équipes, numéro du round…).

#### Pourquoi une mémoire

Un vrai round (`match_169`, carte 1, round 10, sur Ancient). Les T attaquent B, puis leur dernier joueur en vie va poser en A et gagne.

| `seconde` | `vivants_T` | `vivants_CT` | `orientation_T` | `fumees_actives_B` | `bombe_posee` |
|---|---|---|---|---|---|
| 0 | 5 | 5 | -0,10 | 0 | 0 |
| 10 | 5 | 5 | -0,36 | 1,02 | 0 |
| 25 | 5 | 5 | -0,66 | 1,81 | 0 |
| 35 | 2 | 2 | -0,87 | 0,80 | 0 |
| 45 | 1 | 1 | -0,44 | 0,80 | 0 |
| 55 | 1 | 1 | 0,50 | 0 | 0 |
| 65 | 1 | 1 | 0,35 | 0 | 1 |

`orientation_T` vaut `1` quand les T sont sur A, `-1` quand ils sont sur B.

Lue seule, la ligne 55 s montre un T qui va vers A. Elle ne dit plus que l'attaque était sur B vingt secondes plus tôt. Le GRU peut l'avoir retenu.

**Et les rounds précédents ?** La mémoire repart de 0 à chaque round. Ils n'arrivent que par les colonnes connues dès le début du round : score, `momentum_T`, `preference_A_T` et toutes celles en `_prec`.

---

### 2. Ce que calcule le GRU

La couche d'entrée transforme d'abord les 131 nombres de la ligne en 64 : c'est $x_t$. La mémoire $h_t$ est une liste de 64 nombres entre −1 et 1. Au début du round, elle ne contient que des 0.

Puis, à chaque ligne, quatre calculs :

```math
\begin{aligned}
r_t &= \sigma(W_r\,x_t + U_r\,h_{t-1} + b_r) && \text{porte de remise à zéro}\\
z_t &= \sigma(W_z\,x_t + U_z\,h_{t-1} + b_z) && \text{porte de mise à jour}\\
n_t &= \tanh\big(W_n\,x_t + r_t \odot (U_n\,h_{t-1}) + b_n\big) && \text{proposition}\\
h_t &= (1 - z_t) \odot n_t + z_t \odot h_{t-1} && \text{nouvelle mémoire}
\end{aligned}
```

- $W$, $U$ et $b$ sont les **poids**, appris pendant l'entraînement. $W$ s'applique à la ligne, $U$ à la mémoire.
- $\sigma$ est la sigmoïde, entre 0 et 1. $\tanh$ a la même forme, entre −1 et 1.
- $\odot$ multiplie deux listes case par case.

| Calcul | Question à laquelle il répond |
|---|---|
| Remise à zéro $r_t$ | Quelle part de la mémoire sert à préparer la proposition ? Près de 0 : on repart de la ligne seule |
| Mise à jour $z_t$ | Quelle part de la mémoire garde-t-on ? Près de 1 : on garde. Près de 0 : on remplace |
| Proposition $n_t$ | Que mettrait-on en mémoire si on la réécrivait maintenant ? |
| Nouvelle mémoire $h_t$ | Moyenne pondérée de la proposition et de l'ancienne mémoire, avec $z_t$ comme poids |

**Une porte, c'est 64 régressions logistiques** : la même formule qu'au CM 3, avec la ligne et la mémoire comme entrées. Il y en a une par nombre de la mémoire.

C'est la porte $z_t$ qui permet de retenir longtemps. Un réseau récurrent simple réécrit toute sa mémoire à chaque ligne, et oublie vite le début du round.

> [!NOTE]
> **Deux écritures.** Beaucoup de cours inversent le rôle de $z_t$ : près de 1, on remplace. Ici, c'est l'écriture de PyTorch, sans le second biais qu'il ajoute à chaque calcul.

#### Exemple à la main

Un mini-GRU : une mémoire d'un seul nombre et une seule entrée, $x_t = 1$ si les T ont une fumée en place près de B, 0 sinon. Les poids sont choisis à la main :

```math
r_t = \sigma(1 - 2x_t) \qquad z_t = \sigma(2 - 4x_t) \qquad n_t = \tanh(2x_t + r_t\,h_{t-1})
```

Sur le round du tableau précédent :

| `seconde` | $x_t$ | $r_t$ | $z_t$ | $n_t$ | Mémoire $h_t$ |
|---|---|---|---|---|---|
| 0 et 5 | 0 | 0,73 | 0,88 | 0 | **0** |
| 10 | 1 | 0,27 | 0,12 | 0,96 | **0,85** |
| 15 | 1 | 0,27 | 0,12 | 0,98 | **0,96** |
| 20 à 45 | 1 | 0,27 | 0,12 | 0,98 | **0,98** |
| 50 | 0 | 0,73 | 0,88 | 0,61 | **0,94** |
| 55 | 0 | 0,73 | 0,88 | 0,59 | **0,89** |
| 60 | 0 | 0,73 | 0,88 | 0,57 | **0,86** |

Le calcul de la ligne 50 s, quand la fumée vient de disparaître :

- $r = \sigma(1) = 0{,}73$ et $z = \sigma(2) = 0{,}88$
- $n = \tanh(0 + 0{,}73 \times 0{,}98) = 0{,}61$
- $h = 0{,}12 \times 0{,}61 + 0{,}88 \times 0{,}98 = 0{,}94$

À 10 s, la fumée apparaît : $z$ est petit, la mémoire est remplacée d'un coup. À 50 s, elle disparaît : $z$ est grand, la mémoire s'efface lentement. À 60 s, le modèle « se souvient » encore de l'attaque sur B.

Le vrai GRU fait la même chose avec 64 nombres à la fois, et des poids appris. Un nombre de sa mémoire a rarement un sens aussi simple.

---

### 3. Les deux prédictions

À chaque ligne, la mémoire $h_t$ peut d'abord être stabilisée par une couche `LayerNorm` (`NORM_SORTIE`) et régularisée par un `Dropout` (`DROPOUT_SORTIE`), puis passe dans deux petites couches :

- **Vainqueur** : $p = \sigma(w \cdot \tilde{h}_t + b)$, la probabilité que les T gagnent. C'est une régression logistique sur la mémoire.
- **Site** : trois scores $s_0$, $s_1$, $s_2$ (pas de pose, A, B), que le *softmax* change en probabilités dont la somme vaut 1 : $q_k = e^{s_k} / (e^{s_0} + e^{s_1} + e^{s_2})$.

Un round de 19 lignes donne donc 19 prédictions du vainqueur. Le site ne compte qu'avant la pose (`avant_pose` = 1) : après, la réponse est dans les entrées.

---

### 4. La perte : MSE ou cross-entropy

La perte (*loss*) résume l'erreur en un seul nombre. L'entraînement cherche à la faire baisser. Ici, c'est la somme de deux pertes : une pour le vainqueur, une pour le site.

#### La MSE

```math
L_{\text{vainqueur}} = \text{moyenne de } (p - y)^2 \qquad L_{\text{site}} = \text{moyenne de } \sum_{k=0}^{2} (q_k - y_k)^2
```

$y$ vaut 1 si les T gagnent, 0 sinon. $y_k$ vaut 1 pour le vrai site, 0 pour les deux autres.

**Elle est valable ici.** Si, dans une situation, les T gagnent 3 fois sur 10, la réponse qui donne la plus petite MSE est bien $p = 0{,}3$. Et elle se lit facilement : 0 est parfait, 0,25 revient à toujours répondre 0,5 pour le vainqueur.

**À ne pas faire** : la calculer sur le numéro du site (`0`, `1`, `2`). A serait alors « entre » pas de pose et B. C'est le même problème que le codage 1, 2, 3 du CM 3.

#### Son défaut : elle corrige mal les grosses erreurs

Prenons un round gagné par les T. Selon la probabilité $p$ que le modèle leur donnait :

| $p$ | MSE | Cross-entropy | Correction avec la MSE | Correction avec la cross-entropy |
|---|---|---|---|---|
| 0,9 | 0,01 | 0,11 | 0,02 | 0,10 |
| 0,5 | 0,25 | 0,69 | 0,25 | 0,50 |
| 0,1 | 0,81 | 2,30 | 0,16 | 0,90 |
| 0,01 | 0,98 | 4,61 | **0,02** | **0,99** |

La **correction** est la pente de la perte par rapport au score, avant la sigmoïde. Elle vaut $1 - p$ pour la cross-entropy et $2p(1 - p)^2$ pour la MSE.

Dernière ligne : le modèle est sûr de lui et se trompe complètement. La MSE ne le corrige presque pas, car $p$ est en facteur. La cross-entropy le corrige à fond.

#### La cross-entropy

```math
L_{\text{vainqueur}} = \text{moyenne de } -\big[\,y \ln p + (1 - y)\ln(1 - p)\,\big] \qquad L_{\text{site}} = \text{moyenne de } -\ln q_{\text{vrai site}}
```

C'est la perte habituelle en classification, et celle de la régression logistique. Le script MNIST du TP 6 l'utilise aussi (`categorical_crossentropy`).

#### Que choisir

| Perte | Calculée sur | Pour | Contre |
|---|---|---|---|
| **Cross-entropy** | les probabilités | Corrige fort les grosses erreurs | Se lit moins facilement |
| **MSE** | les probabilités | Se lit facilement | Corrige mal les grosses erreurs |
| **MSE** | les scores, sans sigmoïde ni softmax | N'a plus ce défaut. C'est ce que fait `neuralnet` par défaut au TP 6 | Les sorties ne sont plus des probabilités : −0,1 ou 1,2 sont possibles |

**Choix retenu** : entraîner avec la MSE sur les probabilités (*score de Brier*). Le notebook mesure aussi la cross-entropy sur la validation.

Entraîner aussi une version avec la MSE ferait une bonne comparaison dans le rapport, car seule la perte change. Hui et Belkin (2020) trouvent la MSE aussi bonne, ou meilleure, sur beaucoup de jeux de données, mais sans softmax : avec lui, elle apprend moins bien.

---

### 5. L'optimiseur : AdamW

Après chaque *batch* (64 rounds), l'optimiseur change tous les poids. Pour un poids $\theta$, le gradient $g$ dit dans quel sens la perte monte : on va dans l'autre sens.

La version la plus simple est $\theta \leftarrow \theta - \text{lr} \times g$, où `lr` (*learning rate*) règle la taille du pas. AdamW ajoute deux idées :

```math
\begin{aligned}
m &\leftarrow 0{,}9\,m + 0{,}1\,g && \text{moyenne des derniers gradients : la direction}\\
v &\leftarrow 0{,}999\,v + 0{,}001\,g^2 && \text{moyenne de leurs carrés : leur taille habituelle}\\
\theta &\leftarrow \theta - \text{lr}\,\frac{\hat m}{\sqrt{\hat v} + \varepsilon} - \text{lr}\,\lambda\,\theta && \text{le pas, puis le weight decay}
\end{aligned}
```

$\hat m$ et $\hat v$ sont $m$ et $v$ corrigés pour les premiers pas, car les moyennes partent de 0. $\varepsilon$ évite de diviser par 0.

1. **Un pas adapté à chaque poids.** Diviser par la taille habituelle du gradient donne des pas d'environ `lr`, que les gradients soient minuscules ou énormes. Un seul `lr` suffit donc pour tous les poids.
2. **Le W : *weight decay*** ($\lambda$). À chaque pas, chaque poids est tiré un peu vers 0, comme avec Ridge, pour limiter le surapprentissage. Avec Adam et une pénalité Ridge dans la perte, cette force serait elle aussi divisée par $\sqrt{\hat v}$, donc inégale d'un poids à l'autre. AdamW sépare les deux.

**C'est un bon choix** : il est très utilisé et demande peu de réglages. Au premier essai, nous étions partis des valeurs par défaut de PyTorch (`lr=0.001`, `betas=(0.9, 0.999)`, `weight_decay=0.01`). Pour affiner la fin de descente sans osciller autour du minimum, le notebook permet aussi d'activer `ReduceLROnPlateau` (`PATIENCE_LR`), qui divise `lr` par 2 quand la perte de validation plafonne.

Il ne répare pas le défaut de la MSE : il compense des gradients tous trop petits, mais dans un même batch, les grosses erreurs pèsent toujours trop peu.

---

### 6. Les réglages importants

Ne pas confondre :

- les **poids**, que le modèle apprend : 33 668 nombres, dont 8 448 dans la couche d'entrée, 24 960 dans le GRU et 260 dans les sorties. Cela fait 4,5 poids par round de `train`, donc un vrai risque de surapprentissage ;
- les **réglages** (*hyperparamètres*), que l'on choisit.

| Réglage | Rôle | Départ | Trop petit | Trop grand |
|---|---|---|---|---|
| `lr` | Taille des pas d'AdamW | 0,001 | Apprend très lentement | La perte saute ou remonte |
| Époques | Nombre de lectures complètes de `train` | 100, sans arrêt anticipé | N'a pas fini d'apprendre | Apprend `train` par cœur |
| `hidden_size` | Nombres dans la mémoire | 64 | Ne retient pas assez | Surapprentissage, calcul plus long |
| `dropout` | Part des nombres mis à 0 au hasard, à l'entraînement seulement | 0,2 | Surapprentissage | N'apprend plus assez |
| `weight_decay` | Force qui tire les poids vers 0 | 0,01 | Surapprentissage | Modèle trop simple |
| Taille du batch | Rounds lus avant chaque correction | 64 | Corrections bruitées, calcul plus long | Peu de corrections par époque |
| `num_layers` | GRU empilés | 1 | | Beaucoup plus de poids à apprendre |
| `PAS` | Secondes entre deux lignes | 5 | Séquences longues, lignes presque identiques | Rate ce qui se passe entre deux lignes |

**Par où commencer** : `lr` (0,0003, 0,001, 0,003), puis la mémoire (32, 64, 128) et le `dropout` (0,2 à 0,5). Laisser le reste tel quel.

**Arrêt anticipé** (`PATIENCE`). La validation, une vingtaine de matchs, mesure la perte après chaque époque. Avec `PATIENCE = 5`, l'entraînement s'arrête quand elle ne baisse plus depuis 5 époques ; avec `None`, il fait toutes les époques. Dans les deux cas, le modèle reprend les poids de la meilleure. Toujours des matchs entiers, jamais des lignes au hasard : deux lignes d'un même round se ressemblent trop.

**`weight_decay`.** Avec 117 pas par époque, 0,01 ne retire à un poids que 1 % en 10 époques, et 11 % en 100. Pour voir un effet, essayer 0,1 : 11 % en 10 époques, 69 % en 100.

---

### 7. Les pièges

- **`bidirectional=True` est interdit.** Le GRU lirait aussi le round à l'envers, donc la suite du round : il tricherait.
- **Le `dropout` de `nn.GRU` ne fait rien avec une seule couche.** Le mettre dans la couche d'entrée et à la sortie du GRU (`DROPOUT_SORTIE`), avec `nn.Dropout`.
- **`test` ne sert qu'à la fin**, une fois tous les réglages choisis.
- **Comparer à des réponses toutes faites**, sur les rounds de `test` :

| | Vainqueur | Site |
|---|---|---|
| Réponse toute faite | Toujours CT | Toujours « pas de pose » |
| MSE en donnant les fréquences de `train` | 0,25 | 0,63 |

- **Donner les résultats par seconde.** Plus le round avance, plus le vainqueur est facile à prédire. Une règle sans aucun modèle, « le camp qui a le plus de joueurs en vie gagne » (CT en cas d'égalité), a déjà raison dans 54 % des cas à 0 s, 64 % à 30 s, 73 % à 60 s et 80 % à 90 s. C'est elle qu'il faut battre.
- **Rien ne garantit que le GRU batte une forêt aléatoire.** Le tableau contient déjà une partie de la mémoire, dans des colonnes comme `kills_cumules_*` ou `calme_depuis`. Il faut les comparer sur les mêmes lignes.

---

### 8. Dans le code

Tout est dans [gru.ipynb](gru.ipynb). On n'y modifie que la configuration (partie 2), puis on exécute tout. Chaque partie de cette page y a ses réglages :

| Partie | Réglages du notebook |
|---|---|
| 1. Les entrées | `NORMALISATION`, `CASES_VIDES`, `RETIRER` |
| 2. Ce que calcule le GRU | `TAILLE_ENTREE`, `HIDDEN_SIZE`, `NUM_LAYERS` |
| 3. Les deux prédictions | `NORM_SORTIE` (`LayerNorm`), `DROPOUT_SORTIE` |
| 4. La perte | `PERTE` : `'cross-entropy'` ou `'MSE'` |
| 5. AdamW et le pas | `LR`, `PATIENCE_LR` (`ReduceLROnPlateau`), `WEIGHT_DECAY` |
| 6. Les réglages importants | `DROPOUT`, `BATCH`, `EPOQUES` ; `VALIDATION` et `PATIENCE` pour l'arrêt anticipé ; `DONNEES` pour un autre `PAS` |
| 7. Les pièges | `EVALUER_TEST`, à mettre à `True` une seule fois, à la fin |

Le notebook garde les poids de la meilleure époque, mesure les deux pertes sur la validation et compare le GRU, seconde par seconde, aux réponses sans modèle de la partie 7. Il enregistre chaque essai dans `gru_temporel/sortie/`, que Git ignore. [visualisation.ipynb](visualisation.ipynb) en fait des graphiques : apprentissage, bonnes réponses seconde par seconde avec leur marge d'erreur, calibration, erreurs sur le site, rounds en exemple et cartes.

Avec `PERTE = 'MSE'`, il calcule la MSE sur les probabilités, comme dans la partie 4. `nn.MSELoss()` donnerait le même résultat pour le vainqueur, mais diviserait par 3 la perte du site.

`defaite_vs_eco_*` et `awper_comp_*` viennent des autres matchs des équipes. Avec un test tiré au hasard, les matchs des rounds de test y servent aussi : comparer avec `RETIRER` = ces quatre colonnes pour voir ce que cela change. Avec `TEST = 'singapour_2026'`, refaire plutôt l'export temporel avec `--test singapour_2026`.

## Résultats du premier essai

Le 18/12/2026, avec les réglages de départ et l'ancien arrêt anticipé (`PATIENCE = 5`) : l'entraînement s'est arrêté à la 10e époque, et le modèle a gardé les poids de la 5e. 33 732 poids, 3,2 s sur la RTX 5070. Toutes les mesures portent sur la validation : 20 matchs, 737 rounds. Un seul essai, avec une seule graine.

| | Vainqueur, toutes les lignes | Site, avant la pose |
|---|---|---|
| GRU | **75,7 %** | **60,4 %** |
| Sans modèle | 67,2 % : le camp qui a le plus de joueurs en vie | 47,8 % : toujours « pas de pose » |
| Écart | + 8,5 points | + 12,6 points |

La perte MSE du GRU, vainqueur et site additionnés, vaut 0,652. Donner toujours les fréquences de `train` ferait environ 0,88 (0,25 + 0,63, partie 7).

**Seconde par seconde**, en % de bonnes réponses :

| Seconde | Rounds | Vainqueur : GRU | Règle simple | Rounds avant la pose | Site : GRU | « Pas de pose » |
|---|---|---|---|---|---|---|
| 0 | 737 | 63,9 | 51,3 | 737 | 45,7 | 46,3 |
| 15 | 736 | 66,7 | 53,9 | 736 | 51,2 | 46,2 |
| 30 | 730 | 72,1 | 61,6 | 716 | 58,0 | 46,6 |
| 45 | 690 | 74,1 | 66,7 | 639 | 60,9 | 47,1 |
| 60 | 629 | 78,4 | 71,9 | 525 | 65,5 | 49,1 |
| 90 | 416 | 82,9 | 79,8 | 295 | 76,6 | 49,2 |
| 120 | 126 | 92,1 | 85,7 | 0 | — | — |

**Ce qu'on en retient**

1. **Le GRU bat les deux réponses sans modèle**, de 8,5 points sur le vainqueur et de 12,6 points sur le site.
2. **Sur le vainqueur, il apporte le plus en début de round.** À 0 s, tout le monde est en vie : la règle simple dit toujours CT et n'a raison que 51 fois sur 100. Le GRU en est déjà à 64 %, sans doute grâce à l'argent, à l'équipement et au déroulé du match jusque-là. Ensuite, le nombre de joueurs en vie dit presque tout : l'écart tombe à 3 points à 90 s.
3. **Sur le site, il ne sait rien avant que les joueurs bougent.** À 0 s, il ne fait pas mieux que « pas de pose ». L'écart passe à 11 points dès 30 s, puis à 27 points à 90 s : les déplacements trahissent le site visé.
4. **Il surapprend vite.** La perte de `train` baisse à chaque époque, de 0,713 à 0,605. Celle de la validation ne bouge presque plus de la 3e à la 8e époque (0,652 environ), puis remonte : 0,662 à la 10e. Les 100 époques réglées depuis ne devraient donc pas améliorer la validation ; le notebook reprend de toute façon les poids de la meilleure époque. Pour aller plus loin, il faut freiner le surapprentissage : plus de `DROPOUT`, plus de `WEIGHT_DECAY` (0,01 n'a retiré que 0,6 % aux poids en 5 époques), une mémoire plus petite ou un `LR` plus petit.
5. **Les écarts d'une époque à l'autre ne veulent rien dire.** Sur la validation, le vainqueur varie de 74,2 à 75,7 % et le site de 58,2 à 60,4 % selon l'époque. Avec 737 rounds, un pourcentage n'est connu qu'à ± 3 points près environ : pour départager deux réglages, refaire chacun avec 2 ou 3 graines.

**Suite donnée à ce premier essai.** [CONVERGENCE.md](CONVERGENCE.md) détaille les causes de ce plafonnement précoce, les trois ajouts intégrés dans [gru.ipynb](gru.ipynb) (`NORM_SORTIE`, `DROPOUT_SORTIE`, `PATIENCE_LR`), la comparaison entre un essai sur-régularisé (`0,6632`) et le réglage équilibré en cross-entropy (`juste_milieu_ce` : MSE descendue à **0,6472** et cross-entropy à **1,2804**).

> **Réserve importante.** Le test tire des rounds au hasard : ses 233 matchs ont tous des rounds dans `train` ou la validation. Son résultat sera donc optimiste, sans doute meilleur que celui de la validation, qui prend des matchs entiers. Pour mesurer le modèle sur des matchs jamais vus, s'en tenir à la validation, ou mettre `TEST = 'singapour_2026'`.

---

**Sources.** Formules et valeurs par défaut : documentation de PyTorch, [GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) et [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html). GRU : [Cho et al., 2014](https://arxiv.org/abs/1406.1078). AdamW : [Loshchilov et Hutter, 2019](https://arxiv.org/abs/1711.05101). MSE et cross-entropy : [Hui et Belkin, 2020](https://arxiv.org/abs/2006.07322). Cours : sujet, support et script MNIST du TP 6 de ST1. L'exemple à la main, les valeurs de départ et les conseils sont des explications, pas des résultats mesurés sur nos données.
