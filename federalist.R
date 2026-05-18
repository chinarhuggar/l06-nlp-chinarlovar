# Federalist Papers Authorship Prediction
# STAT 301-3 — L06 NLP Bonus Lab

# --- Load packages ------------------
library(tidyverse)
library(tidymodels)
library(textrecipes)
library(stopwords)
library(xgboost)
library(doParallel)

# --- Parallel processing -----------------
cores <- parallel::detectCores() - 1
cl <- makePSOCKcluster(cores)
registerDoParallel(cl)
cat("Using", cores, "cores for parallel processing\n")

# --- Load data ---------------
load("data/federalist.rda")

glimpse(federalist)
table(federalist$author, useNA = "ifany")

# --- Data preparation ------------------
# Exclude Jay: disputed papers are between Hamilton and Madison only
federalist_known <- federalist |> 
  filter(author %in% c("Hamilton", "Madison")) |> 
  mutate(author = factor(author))

# Disputed papers have NA author
federalist_disputed <- federalist |> 
  filter(is.na(author))

federalist_known |> count(author)
cat("Disputed papers:", nrow(federalist_disputed), "\n")

# --- Train/test split -----------
set.seed(5677)

fed_split <- initial_split(federalist_known, prop = 0.80, strata = author)
fed_train <- training(fed_split)
fed_test  <- testing(fed_split)

# --- Resampling ----------------
set.seed(5677)
fed_folds <- vfold_cv(fed_train, v = 5, strata = author)

# --- Recipe -----------------
fed_rec <- recipe(author ~ text, data = fed_train) |> 
  step_tokenize(text) |> 
  step_stopwords(text) |> 
  step_tokenfilter(text, max_tokens = 500) |> 
  step_tfidf(text) |> 
  step_normalize(all_predictors())

# --- Model 1: Lasso Logistic Regression --------------
log_spec <- logistic_reg(penalty = tune(), mixture = 1) |> 
  set_engine("glmnet") |> 
  set_mode("classification")

log_wf <- workflow() |> 
  add_recipe(fed_rec) |> 
  add_model(log_spec)

log_grid <- grid_regular(penalty(range = c(-4, 0)), levels = 20)

# --- Model 2: Random Forest --------------------------
rf_spec <- rand_forest(mtry = tune(), min_n = tune(), trees = 200) |> 
  set_engine("ranger") |> 
  set_mode("classification")

rf_wf <- workflow() |> 
  add_recipe(fed_rec) |> 
  add_model(rf_spec)

rf_grid <- grid_regular(
  mtry(range = c(5, 50)),
  min_n(range = c(2, 20)),
  levels = 3
)

# --- Model 3: Boosted Trees (XGBoost) ---------------------------------------
boost_spec <- boost_tree(mtry = tune(), learn_rate = tune(), trees = 200) |> 
  set_engine("xgboost") |> 
  set_mode("classification")

boost_wf <- workflow() |> 
  add_recipe(fed_rec) |> 
  add_model(boost_spec)

boost_grid <- grid_regular(
  mtry(range = c(5, 50)),
  learn_rate(range = c(-3, -1)),
  levels = 3
)

# --- Tune models -------------------
ctrl <- control_grid(save_pred = TRUE)

log_res <- tune_grid(
  log_wf,
  resamples = fed_folds,
  grid = log_grid,
  control = ctrl,
  metrics = metric_set(accuracy, roc_auc)
)

rf_res <- tune_grid(
  rf_wf,
  resamples = fed_folds,
  grid = rf_grid,
  control = ctrl,
  metrics = metric_set(accuracy, roc_auc)
)

boost_res <- tune_grid(
  boost_wf,
  resamples = fed_folds,
  grid = boost_grid,
  control = ctrl,
  metrics = metric_set(accuracy, roc_auc)
)

# --- Compare models -----------
log_best   <- show_best(log_res, metric = "accuracy", n = 1)
rf_best    <- show_best(rf_res, metric = "accuracy", n = 1)
boost_best <- show_best(boost_res, metric = "accuracy", n = 1)

model_comparison <- bind_rows(
  log_best   |> mutate(model = "Lasso Logistic"),
  rf_best    |> mutate(model = "Random Forest"),
  boost_best |> mutate(model = "XGBoost")
) |> 
  select(model, mean, std_err)

# --- Select best model and finalize --------------------
best_params <- select_best(log_res, metric = "accuracy")
final_wf <- finalize_workflow(log_wf, best_params)

final_fit <- last_fit(final_wf, fed_split, metrics = metric_set(accuracy, roc_auc))

# --- Predict disputed papers -------------------
final_model <- final_wf |> 
  fit(data = federalist_known)

disputed_preds <- augment(final_model, new_data = federalist_disputed) |> 
  select(name, title, .pred_class, .pred_Hamilton, .pred_Madison)

# --- Visualizations -------------------------------------
dir.create("figures", showWarnings = FALSE)

model_comparison |> 
  ggplot(aes(x = reorder(model, mean), y = mean)) +
  geom_col(fill = "blue") +
  geom_errorbar(aes(ymin = mean - std_err, ymax = mean + std_err), width = 0.2) +
  coord_flip() +
  labs(title = "Cross-Validated Accuracy by Model", x = NULL, y = "Accuracy") +
  theme_minimal()
ggsave("figures/model_comparison.png", width = 7, height = 4)

disputed_preds |> 
  mutate(name = fct_reorder(name, .pred_Madison)) |> 
  ggplot(aes(x = name, y = .pred_Madison)) +
  geom_col(fill = "forestgreen", alpha = 0.8) +
  geom_hline(yintercept = 0.5, linetype = "dashed", color = "red") +
  coord_flip() +
  labs(title = "Predicted Probability of Madison Authorship",
       subtitle = "Disputed Federalist Papers", x = NULL, y = "P(Madison)") +
  theme_minimal()
ggsave("figures/disputed_predictions.png", width = 7, height = 5)

autoplot(log_res, metric = "accuracy") +
  labs(title = "Lasso Logistic Regression Tuning Results") +
  theme_minimal()
ggsave("figures/log_tuning.png", width = 7, height = 4)

stopCluster(cl)
