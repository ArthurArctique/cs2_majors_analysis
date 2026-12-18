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

work_dir <- "C:/Users/User/OneDrive/Documenten/Master_Bioinformatique_Rennes/Master_1/Projets/Semestre_1/ST1_plus_ou_moins/cs2_majors_analysis/par_match"
setwd(work_dir)

match_cs2_file_parquet <- match_cs2_file_parquet <- list.files()
match_cs2_file_parquet <- match_cs2_file_parquet[file.exists(match_cs2_file_parquet)]

cs2_matches <- NULL
for(i in 1:length(match_cs2_file_parquet)) {
  tab <- read_parquet(match_cs2_file_parquet[i], header = T)
  cs2_matches <- rbind(cs2_matches, tab)
  tab <- NULL
}

#### Création des datasets d'étude ####

cs2_names <- cs2_matches[, c(1:2, 7:10)]
cs2_anonymous <- cs2_matches[, -c(1:2, 7:10)] # Dataset anonymisé pour éviter les biais

# Recodage de la variable site
cs2_anonymous$site <- ifelse(
  is.na(cs2_anonymous$site), NA,
  ifelse(cs2_anonymous$site == 0, "Z",
         ifelse(cs2_anonymous$site == 1, "A",
                ifelse(cs2_anonymous$site == 2, "B", NA)))
)

#### Création des jeux de données train et test ####

set.seed(2026)

ids_train <- sample(
  1:nrow(cs2_anonymous),
  size = 0.75 * nrow(cs2_anonymous),
  replace = FALSE
)

cs2_train <- na.omit(cs2_anonymous[ids_train, ])
cs2_test <- na.omit(cs2_anonymous[-ids_train, ])


#### One hot encoding des variables explicatives ####

library(tidymodels)

recette <- recipe(~ ., data = cs2_train) %>%
  update_role(vainqueur, site, new_role = "outcome") %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE)

recette_prep <- prep(recette)

cs2_train_encoded <- bake(recette_prep, new_data = cs2_train)
cs2_test_encoded <- bake(recette_prep, new_data = cs2_test)

#### Entraînement du réseau de neurones ####

library(neuralnet)

neural_net_cs2 <- neuralnet(
  vainqueur + site ~ .,
  data = cs2_train_encoded,
  hidden = 5,
  linear.output = FALSE
)

# Faire une branche "Modèle R" sur le github, et y mettre le script R
# Attention : IL ne faur surtout pas que les données soient dans le github
# Tout ça en ligne de commande