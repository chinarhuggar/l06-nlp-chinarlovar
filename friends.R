
# Friends Dialogue — Speaker Prediction via NLP
# STAT 301-3 — L06 NLP Bonus Lab


# --- Load packages -----------------------------
library(tidyverse)
library(tidymodels)
library(textrecipes)
library(friends)
library(stopwords)
library(xgboost)
library(doParallel)

# --- Parallel processing ------------------
cores <- parallel::detectCores() - 1
cl <- makePSOCKcluster(cores)
registerDoParallel(cl)

# --- Load & explore data --------------------
data(friends)
glimpse(friends)

main_cast <- c("Monica Geller", "Ross Geller", "Chandler Bing",
               "Joey Tribbiani", "Rachel Green", "Phoebe Buffay")

friends_main <- friends |> 
  filter(speaker %in% main_cast) |> 
  filter(str_length(text) > 10) |> 
  mutate(speaker = factor(speaker))

# utterances per character
friends_main |> count(speaker, sort = TRUE) |> print()

# --- Downsample for balance -------------------------
set.seed(5677)

friends_balanced <- friends_main |> 
  group_by(speaker) |> 
  slice_sample(n = 2000) |> 
  ungroup()

friends_balanced |> count(speaker) |> print()

# --- Train/test split -------------------
set.seed(5677)

friends_split <- initial_split(friends_balanced, prop = 0.80, strata = speaker)
friends_train <- training(friends_split)
friends_test  <- testing(friends_split)

cat("Training set:", nrow(friends_train), "\n")
cat("Testing set:", nrow(friends_test), "\n")

# --- Resampling ---------------------------
set.seed(5677)
friends_folds <- vfold_cv(friends_train, v = 3, strata = speaker)

# --- Recipe ----------------------------------
friends_rec <- recipe(speaker ~ text, data = friends_train) |> 
  step_tokenize(text) |> 
  step_stopwords(text) |> 
  step_tokenfilter(text, max_tokens = 300) |> 
  step_tfidf(text) |> 
  step_normalize(all_predictors())

# --- Model 1: Multinomial Lasso ---------------------
multinom_spec <- multinom_reg(penalty = tune(), mixture = 1) |> 
  set_engine("glmnet") |> 
  set_mode("classification")

multinom_wf <- workflow() |> 
  add_recipe(friends_rec) |> 
  add_model(multinom_spec)

multinom_grid <- grid_regular(penalty(range = c(-4, 0)), levels = 20)

# --- Model 2: Random Forest ---------------------
rf_spec <- rand_forest(mtry = tune(), min_n = tune(), trees = 200) |> 
  set_engine("ranger") |> 
  set_mode("classification")

rf_wf <- workflow() |> 
  add_recipe(friends_rec) |> 
  add_model(rf_spec)

rf_grid <- grid_regular(
  mtry(range = c(10, 75)),
  min_n(range = c(2, 20)),
  levels = 3
)

# --- Model 3: Boosted Trees (XGBoost) -------------------------
boost_spec <- boost_tree(mtry = tune(), learn_rate = tune(), trees = 200) |> 
  set_engine("xgboost") |> 
  set_mode("classification")

boost_wf <- workflow() |> 
  add_recipe(friends_rec) |> 
  add_model(boost_spec)

boost_grid <- grid_regular(
  mtry(range = c(10, 75)),
  learn_rate(range = c(-3, -1)),
  levels = 3
)

# --- Tune models ----------------------
ctrl <- control_grid(save_pred = TRUE)

multinom_res <- tune_grid(
  multinom_wf,
  resamples = friends_folds,
  grid = multinom_grid,
  control = ctrl,
  metrics = metric_set(accuracy, roc_auc)
)

rf_res <- tune_grid(
  rf_wf,
  resamples = friends_folds,
  grid = rf_grid,
  control = ctrl,
  metrics = metric_set(accuracy, roc_auc)
)

boost_res <- tune_grid(
  boost_wf,
  resamples = friends_folds,
  grid = boost_grid,
  control = ctrl,
  metrics = metric_set(accuracy, roc_auc)
)

# --- Compare models --------------
multinom_best <- show_best(multinom_res, metric = "accuracy", n = 1)
rf_best       <- show_best(rf_res, metric = "accuracy", n = 1)
boost_best    <- show_best(boost_res, metric = "accuracy", n = 1)

model_comparison <- bind_rows(
  multinom_best |> mutate(model = "Lasso Multinomial"),
  rf_best       |> mutate(model = "Random Forest"),
  boost_best    |> mutate(model = "XGBoost")
) |> 
  select(model, mean, std_err)

print(model_comparison)

# --- Select best model and finalize ----------------
best_params <- select_best(multinom_res, metric = "accuracy")
final_wf <- finalize_workflow(multinom_wf, best_params)

final_fit <- last_fit(final_wf, friends_split, metrics = metric_set(accuracy, roc_auc))

# --- Results -------------------
test_preds <- collect_predictions(final_fit)

conf_mat_result <- test_preds |> 
  conf_mat(truth = speaker, estimate = .pred_class)

# --- Visualizations --------------------
dir.create("figures", showWarnings = FALSE)

model_comparison |> 
  ggplot(aes(x = reorder(model, mean), y = mean)) +
  geom_col(fill = "blue") +
  geom_errorbar(aes(ymin = mean - std_err, ymax = mean + std_err), width = 0.2) +
  geom_hline(yintercept = 1/6, linetype = "dashed", color = "red", linewidth = 0.8) +
  annotate("text", x = 0.7, y = 1/6 + 0.02, label = "Random Guess", color = "red") +
  coord_flip() +
  labs(title = "Cross-Validated Accuracy by Model",
       subtitle = "Friends Speaker Prediction (6-class)", x = NULL, y = "Accuracy") +
  theme_minimal()
ggsave("figures/friends_model_comparison.png", width = 7, height = 4)

test_preds |> 
  conf_mat(truth = speaker, estimate = .pred_class) |> 
  autoplot(type = "heatmap") +
  labs(title = "Confusion Matrix — Speaker Prediction") +
  theme(axis.text.x = element_text(angle = 30, hjust = 1))
ggsave("figures/friends_confusion_matrix.png", width = 7, height = 6)

test_preds |> 
  group_by(speaker) |> 
  summarise(
    correct = sum(speaker == .pred_class),
    total = n(),
    accuracy = correct / total
  ) |> 
  ggplot(aes(x = reorder(speaker, accuracy), y = accuracy)) +
  geom_col(fill = "red", alpha = 0.8) +
  coord_flip() +
  labs(title = "Per-Character Classification Accuracy", x = NULL, y = "Accuracy") +
  theme_minimal()
ggsave("figures/friends_per_character.png", width = 7, height = 4)

autoplot(multinom_res, metric = "accuracy") +
  labs(title = "Multinomial Lasso Tuning Results") +
  theme_minimal()
ggsave("figures/friends_multinom_tuning.png", width = 7, height = 4)

stopCluster(cl)

