#### ST1.2 2026-2027 ####
# Script R du projet de ST1.2, UE gérée par le Pr.Yann Le Cunff
# Auteurs : Malek Bennabi, Alexis Le Dain, Arthur Le Dévéhat, Hugo Lefrançois
# Date : 17/12/2026
########################

#### Liste des librairies installées ####

library(arrow)
library(ade4)
library(viridis)
library(arrow)
library(dplyr)
library(tidyr)
library(FactoMineR)
library(factoextra)
library(corrplot)
library(ggplot2)

#### Création du dataset global ####

candidats <- c(
  "par_match",
  "temporel/sortie/5s/par_match",
  "."
)
dossier_parquet <- candidats[dir.exists(candidats)][1]

old_wd <- setwd(dossier_parquet)
match_cs2_file_parquet <- list.files(
  pattern = "\\.parquet$",
  full.names = FALSE
)
match_cs2_file_parquet <- match_cs2_file_parquet[
  !is.na(match_cs2_file_parquet) & file.exists(match_cs2_file_parquet)
]

if (length(match_cs2_file_parquet) == 0) {
  setwd(old_wd)
  stop("Aucun fichier .parquet valide trouvé dans : ", dossier_parquet)
}

cs2_matches <- NULL
for(i in 1:length(match_cs2_file_parquet)) {
  tab <- read_parquet(match_cs2_file_parquet[i])
  cs2_matches <- rbind(cs2_matches, tab)
  tab <- NULL
}
setwd(old_wd)

#### Création des datasets d'étude ####

cs2_names <- cs2_matches[, c(1:2, 7:10)]
cs2_anonymous <- cs2_matches[, -c(2, 7:10)] %>% select(-any_of(c("T_gagne", "avant_pose"))) # Dataset anonymisé pour éviter les biais

# Recodage de la variable site
cs2_anonymous$site <- ifelse(
  is.na(cs2_anonymous$site), NA,
  ifelse(cs2_anonymous$site == 0, "Z",
         ifelse(cs2_anonymous$site == 1, "A",
                ifelse(cs2_anonymous$site == 2, "B", NA)))
)

#### Création des jeux de données train et test ####

set.seed(2026)
matchs_train <- sample(
  unique(cs2_matches$match),
  size = floor(0.75 * length(unique(cs2_matches$match))),
  replace = FALSE
)

cs2_train <- cs2_anonymous %>% filter(match %in% matchs_train) %>% select(-match) %>% na.omit()
cs2_test  <- cs2_anonymous %>% filter(!(match %in% matchs_train)) %>% select(-match) %>% na.omit()


#### One hot encoding des variables explicatives ####

library(tidymodels)

recette <- recipe(~ ., data = cs2_train) %>%
  update_role(vainqueur, site, new_role = "outcome") %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE)

recette_prep <- prep(recette)

cs2_train_encoded <- bake(recette_prep, new_data = cs2_train)
cs2_test_encoded <- bake(recette_prep, new_data = cs2_test)

#### Entraînement du réseau de neurones ####
# Ce réseau de neurones n'a jamais tourné jusqu'au bout : trop lourd pour nos ordinateurs. Il n'a donc pas de résultat.

library(neuralnet)

neural_net_cs2 <- neuralnet(
  vainqueur + site ~ .,
  data = cs2_train_encoded,
  hidden = 5,
  linear.output = FALSE
)