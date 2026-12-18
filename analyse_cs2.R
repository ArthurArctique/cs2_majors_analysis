#### ST1 (ST1-1 & ST1-2) 2026-2027 - Projet Counter-Strike 2 ####
# Projet d'apprentissage statistique (UE gérée par le Pr. Yann Le Cunff)
# Auteurs : Malek Bennabi, Alexis Le Dain, Arthur Le Dévéhat, Hugo Lefrançois
# Date : 18/12/2026
#################################################################

#### Description des données ####
#
# 1. Récolte et structure du jeu de données
# Les données proviennent de 233 matchs officiels disputés lors de 6 Majors de
# Counter-Strike 2 (Copenhague 2024, Shanghai 2024, Austin 2025, Budapest 2025,
# Cologne 2026 et Singapour 2026). Les fichiers de rediffusion (.dem), issus de
# dépôts Kaggle et de l'export du groupe, ont été extraits en Python à l'aide
# de la bibliothèque awpy (v3.5.0) et enregistrés à raison d'un fichier .parquet
# par match dans le dossier "par_match/".
# L'ensemble réunit 468 cartes jouées et 10 195 rounds, échantillonnés toutes
# les 5 secondes à partir de la fin du freeze time (seconde = 0), soit 193 624
# lignes au total (environ 19 lignes par round) et 111 colonnes.
#
# 2. Signification des colonnes (conventions : _T = camp Terroriste qui porte la
#    bombe, _CT = camp Contre-Terroriste qui défend les sites A et B, _prec =
#    statistique calculée uniquement sur les rounds précédents du même match) :
#
# - Identifiants (retirés avant modélisation pour éviter d'apprendre les noms) :
#   match, major, equipe_T, equipe_CT, awper_T, awper_CT (joueur principal AWP).
#
# - Variables cibles et indicateurs d'issue (attention aux fuites de données) :
#   * vainqueur : camp gagnant du round ("T" ou "CT") -> cible de la Question 1.
#   * T_gagne : recodage binaire exact de vainqueur (1 si T, 0 si CT) -> exclu.
#   * site : lieu de pose de la bombe sur le round (0 / "Z" = aucune pose,
#     1 / "A" = site A, 2 / "B" = site B) -> cible de la Question 2.
#   * avant_pose : vaut 1 tant que la bombe n'est pas posée, 0 après la pose.
#     La prédiction de "site" ne porte que sur les instants avant la pose
#     (avant_pose == 1), car après la pose le site est déjà connu dans le round.
#
# - Contexte de la manche et du temps :
#   numero_carte (n° de carte dans le match), carte (nom de la map : de_mirage,
#   de_dust2, de_ancient...), round (n° du round), seconde (0, 5, 10...),
#   temps_restant (secondes avant la fin réglementaire de la phase en cours).
#
# - Forces en vie et équipement à l'instant t :
#   vivants_*, avantage_numerique (vivants_T - vivants_CT), pv_* (somme des PV,
#   de 0 à 500), armure_vivants_*, casques_vivants_*, kits_vivants_CT (kits de
#   désamorçage), armes_principales_*, awp_vivants_*, equip_vivants_* ($),
#   niveau_equip_* / type_achat_* (6 niveaux : pistol, full_eco, eco, force,
#   buy, full_buy), avantage_materiel (log-ratio de l'équipement pondéré par
#   les PV des survivants), util_restant_* (grenades en main), aveugles_*.
#
# - Bombe, positions spatiales (maillage NavMesh d'awpy) et contrôle de carte :
#   bombe_posee, temps_depuis_pose, bombe_au_sol, dist_bombe_site (temps de
#   trajet marche bombe-site), pres_bombe_*, en_desamorcage, pres_A_* / pres_B_*
#   et presence_A / presence_B (proximité pondérée par les PV autour de A ou B),
#   orientation_* et orientation_bombe (+1 vers A, -1 vers B), zone_T et
#   T_en_moitie_CT (part du territoire CT contrôlée par les T), dispersion_*,
#   vitesse_T, part_marche_T, approche_A_T / approche_B_T, rotation_CT.
#
# - Combats et grenades depuis le début du round :
#   premier_kill (+1 si T, -1 si CT, 0 sinon), premier_kill_venge,
#   kills_cumules_*, kills_recents_*, trades_* (kills vengés en ~5 s),
#   kills_utilitaires_*, degats_cumules_*, degats_recents_*, calme_depuis,
#   flash_lancees_*, smoke_lancees_*, he_lancees_*, molotov_lances_*,
#   aveuglements_*, fumees_actives_A/B, feux_actifs_A/B, pression_grenades_T,
#   indice_attaque_A (synthèse directionnelle d'attaque vers le site A).
#
# - Économie initiale et dynamique inter-rounds (_prec) :
#   valeur_equip_debut_*, argent_debut_*, log_ratio_equip, ecart_score
#   (score_T - score_CT), rounds_manquants_*, momentum_T (moyenne pondérée des
#   rounds récents), preference_A_T (part historique des poses en A),
#   entry_*_prec, adr_*_prec (dégâts moyens par joueur/round), rating_awp_*_prec
#   (score approché de l'AWPer ; génère des NA aux tout premiers rounds faute
#   d'historique, filtrés ci-dessous via na.omit(), conservant ~90 % des lignes).


#### 1. Chargement des librairies ####

library(arrow)
library(dplyr)
library(ranger)
library(tidymodels)
library(neuralnet)


#### 2. Chargement des fichiers Parquet (chemin relatif) ####

dossier_parquet <- if (dir.exists("par_match")) "par_match" else "."

match_cs2_file_parquet <- list.files(
  path = dossier_parquet,
  pattern = "\\.parquet$",
  full.names = TRUE
)

match_cs2_file_parquet <- match_cs2_file_parquet[
  !dir.exists(match_cs2_file_parquet) & file.size(match_cs2_file_parquet) > 0
]

if (length(match_cs2_file_parquet) == 0) {
  stop("Aucun fichier .parquet trouvé dans 'par_match/' (répertoire courant : ", getwd(), ")")
}

cs2_matches <- lapply(match_cs2_file_parquet, read_parquet) %>%
  bind_rows()


#### 3. Découpage Train / Test par match et nettoyage commun ####

# Découpage 75 % / 25 % au niveau des matchs (et non des lignes), afin que les
# lignes successives à 5 s d'un même round ne soient jamais partagées entre
# l'entraînement et le test.
set.seed(2026)
matchs_uniques <- unique(cs2_matches$match)
matchs_train <- sample(
  matchs_uniques,
  size = floor(0.75 * length(matchs_uniques)),
  replace = FALSE
)
cs2_matches$est_train <- cs2_matches$match %in% matchs_train

# Retrait des colonnes d'identification (anonymisation des équipes et joueurs)
cols_identifiants <- c("match", "major", "equipe_T", "equipe_CT", "awper_T", "awper_CT")
cs2_names <- cs2_matches %>% select(any_of(cols_identifiants))
cs2_anonymous <- cs2_matches %>% select(-any_of(cols_identifiants))

# Suppression d'éventuelles colonnes binaires / listes non supportées
cols_binaires <- names(cs2_anonymous)[sapply(cs2_anonymous, function(x) {
  inherits(x, c("arrow_binary", "blob", "vctrs_list_of", "list"))
})]
if (length(cols_binaires) > 0) {
  cs2_anonymous <- cs2_anonymous %>% select(-all_of(cols_binaires))
}

# Recodage de la cible site (0 = Z pas de pose, 1 = site A, 2 = site B) et des textes
cs2_anonymous$site <- factor(
  cs2_anonymous$site,
  levels = c(0, 1, 2),
  labels = c("Z", "A", "B")
)

cs2_anonymous <- cs2_anonymous %>%
  mutate(across(where(is.character), as.factor))


###############################################################################
#### BLOC D'ANALYSE 1                                                      ####
#### Question 1 : À chaque instant (toutes les 5 s) d'un round, peut-on    ####
####              prédire quel camp (T ou CT) va remporter le round ?      ####
###############################################################################

# Préparation sans fuite de données : on retire la seconde cible (site),
# l'indicateur avant_pose et surtout T_gagne (copie 0/1 exacte de vainqueur).
cs2_vainqueur <- cs2_anonymous %>%
  select(-any_of(c("site", "T_gagne", "avant_pose"))) %>%
  na.omit() %>%
  mutate(vainqueur = droplevels(as.factor(vainqueur)))

train_v <- cs2_vainqueur %>% filter(est_train) %>% select(-est_train)
test_v  <- cs2_vainqueur %>% filter(!est_train) %>% select(-est_train)

baseline_v <- max(prop.table(table(test_v$vainqueur))) * 100
cat("\n--- Question 1 (Vainqueur) | Baseline classe majoritaire :",
    round(baseline_v, 2), "% ---\n")


#### Méthode 1A : Forêt aléatoire (Random Forest via ranger) ####

rf_vainqueur <- ranger(
  vainqueur ~ .,
  data = train_v,
  num.trees = 500,
  importance = "impurity",
  seed = 2026
)

pred_rf_v <- predict(rf_vainqueur, data = test_v)$predictions
acc_rf_v  <- mean(pred_rf_v == test_v$vainqueur) * 100

cat("\n=== Question 1A - Matrice de confusion Random Forest (Vainqueur) ===\n")
print(table(Reel = test_v$vainqueur, Predit = pred_rf_v))
cat("Accuracy Random Forest (Vainqueur) :", round(acc_rf_v, 2), "%\n")
cat("\nTop 10 des variables les plus importantes (Vainqueur) :\n")
print(head(sort(rf_vainqueur$variable.importance, decreasing = TRUE), 10))

# --- Analyse et interprétation (Méthode 1A - Random Forest sur Vainqueur) ---
# [À COMPLÉTER APRÈS EXÉCUTION :
#  - Reporter l'accuracy obtenue sur les matchs de test (attendue autour de
#    73-75 %) et la comparer à la baseline majoritaire (~51 %).
#  - Commenter l'équilibre de la matrice de confusion entre CT et T.
#  - Interpréter les variables en tête d'importance (impureté de Gini) : ce sont
#    logiquement les indicateurs d'avantage immédiat dans le round (avantage
#    numérique / joueurs vivants, PV et équipement restant des survivants,
#    avantage matériel, état de la bombe), bien devant l'historique _prec, car
#    plus le round avance, plus le rapport de force instantané détermine l'issue.]


#### Méthode 1B : Réseau de neurones artificiels (neuralnet) ####

# Encodage binaire 0/1 de la cible comme vu en TP (1 = victoire T, 0 = victoire CT)
train_nn_base <- train_v %>%
  mutate(vainqueur_num = ifelse(vainqueur == "T", 1, 0)) %>%
  select(-vainqueur)

test_nn_base <- test_v %>%
  mutate(vainqueur_num = ifelse(vainqueur == "T", 1, 0)) %>%
  select(-vainqueur)

# Sous-échantillonnage reproductible de l'entraînement pour neuralnet (Rprop+
# en batch complet sur CPU), tout en évaluant sur l'intégralité du jeu de test.
set.seed(2026)
idx_nn <- sample(seq_len(nrow(train_nn_base)), size = min(3000, nrow(train_nn_base)))
train_nn_sub <- train_nn_base[idx_nn, ]

# One-hot encoding des facteurs, retrait des colonnes constantes et centrage-réduction
recette_nn <- recipe(vainqueur_num ~ ., data = train_nn_sub) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

recette_nn_prep <- prep(recette_nn, training = train_nn_sub)
train_nn_enc <- as.data.frame(bake(recette_nn_prep, new_data = train_nn_sub))
test_nn_enc  <- as.data.frame(bake(recette_nn_prep, new_data = test_nn_base))

set.seed(2026)
neural_net_cs2 <- neuralnet(
  vainqueur_num ~ .,
  data = train_nn_enc,
  hidden = 5,
  linear.output = FALSE,
  threshold = 0.1,
  stepmax = 1e5
)

if (!is.null(neural_net_cs2$weights)) {
  proba_nn_v <- as.vector(predict(neural_net_cs2, test_nn_enc))
  pred_nn_v  <- factor(ifelse(proba_nn_v >= 0.5, "T", "CT"), levels = levels(test_v$vainqueur))
  acc_nn_v   <- mean(pred_nn_v == test_v$vainqueur) * 100

  cat("\n=== Question 1B - Matrice de confusion Neuralnet (Vainqueur) ===\n")
  print(table(Reel = test_v$vainqueur, Predit = pred_nn_v))
  cat("Accuracy Neuralnet (Vainqueur) :", round(acc_nn_v, 2), "%\n")
} else {
  warning("neuralnet n'a pas convergé dans stepmax : augmenter stepmax ou threshold.")
}

# --- Analyse et interprétation (Méthode 1B - Réseau de neurones sur Vainqueur) ---
# [À COMPLÉTER APRÈS EXÉCUTION :
#  - Reporter l'accuracy obtenue par le perceptron multicouche (1 couche cachée
#    de 5 neurones, entrées centrées-réduites) sur les mêmes matchs de test.
#  - Comparer sa performance à la baseline (~51 %) et à la Random Forest :
#    expliquer l'écart éventuel par le sous-échantillonnage nécessaire à
#    l'algorithme Rprop+ de neuralnet et par la capacité des forêts aléatoires
#    à capturer des seuils non linéaires sur tout le volume de données tabulaires.]


###############################################################################
#### BLOC D'ANALYSE 2                                                      ####
#### Question 2 : Avant que la bombe ne soit posée, peut-on prédire si     ####
####              elle sera posée sur A, sur B, ou pas posée du tout (Z) ? ####
###############################################################################

# On se place strictement avant la pose (avant_pose == 1) : après la pose, la
# bombe est déjà sur A ou B et il n'y a plus rien à prédire. On retire vainqueur,
# T_gagne, avant_pose ainsi que les variables post-pose constantes à 0 avant pose.
cs2_site <- cs2_anonymous %>%
  filter(avant_pose == 1) %>%
  select(-any_of(c(
    "vainqueur", "T_gagne", "avant_pose",
    "bombe_posee", "temps_depuis_pose", "en_desamorcage"
  ))) %>%
  na.omit() %>%
  mutate(site = droplevels(as.factor(site)))

train_s <- cs2_site %>% filter(est_train) %>% select(-est_train)
test_s  <- cs2_site %>% filter(!est_train) %>% select(-est_train)

baseline_s <- max(prop.table(table(test_s$site))) * 100
cat("\n--- Question 2 (Site avant pose) | Baseline classe majoritaire (Z) :",
    round(baseline_s, 2), "% ---\n")


#### Méthode 2 : Forêt aléatoire multiclasse (Random Forest via ranger) ####

rf_site <- ranger(
  site ~ .,
  data = train_s,
  num.trees = 500,
  importance = "impurity",
  seed = 2026
)

pred_rf_s <- predict(rf_site, data = test_s)$predictions
acc_rf_s  <- mean(pred_rf_s == test_s$site) * 100

cat("\n=== Question 2 - Matrice de confusion Random Forest (Site : Z / A / B) ===\n")
print(table(Reel = test_s$site, Predit = pred_rf_s))
cat("Accuracy Random Forest (Site avant pose) :", round(acc_rf_s, 2), "%\n")
cat("\nTop 10 des variables les plus importantes (Site avant pose) :\n")
print(head(sort(rf_site$variable.importance, decreasing = TRUE), 10))

# --- Analyse et interprétation (Méthode 2 - Random Forest sur Site) ---
# [À COMPLÉTER APRÈS EXÉCUTION :
#  - Reporter l'accuracy à 3 classes sur test_s (attendue autour de 58-61 %) et
#    la comparer à la baseline consistant à prédire systématiquement "Z" (pas de
#    pose, ~49 % des lignes avant pose).
#  - Lire la matrice de confusion 3x3 : au début du round (0-20 s), les trois
#    issues se ressemblent encore beaucoup, tandis qu'à l'approche de l'exécution
#    sur site, A et B se distinguent nettement ; commenter les confusions avec Z
#    (rounds qui s'achèvent aux éliminations avant que le porteur ne pose).
#  - Interpréter le Top 10 des variables : contrairement à la Question 1 dominée
#    par le bilan des PV/vivants, la prédiction du site repose d'abord sur la
#    géométrie du déplacement (orientation_bombe, dist_bombe_site, orientation_T,
#    proximité pres_A_T / pres_B_T, indice_attaque_A) et le temps écoulé.]


#### Note complémentaire (hors barème R) ####
# Un prolongement séquentiel en Python (réseau récurrent GRU lisant la trajectoire
# complète du round de 5 s en 5 s, évalué par validation croisée sur les matchs)
# est fourni à titre de bonus dans le dossier "bonus_python/" :
# - Dépôt GitHub : https://github.com/ArthurArctique/cs2_majors_analysis
# - Modèle GRU publié : https://huggingface.co/ArthurArctique/cs2_majors_gru
