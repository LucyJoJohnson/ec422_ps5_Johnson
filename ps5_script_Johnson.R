library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)

# 2.1 The Data
fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]
mean (y_val)
mean(y_train)
# Both means are close to zero (mean of y_val is -.005 and mean of y_train is .00253). This tells me that the level of the unemployment rate does not change from sample to sample. Therefore, the unemployment rate is probably not too high and not too low.

# 2.2 Choose lambda on a validation sample
grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)
# For the lasso method, the lambda is .0126, and for the ridge method the lambda is .2868. Both ends of the plot forecast badly. The too-small lambda under fits the forecast model to the data because the penalty is so big that the model ignores the predictors. The very small lambda over fits the forecast model to the data because the predicting coefficients are too large and create a pattern that does not fit exactly the validation sample. 

# 2.3 Which variables does the lasso select?
first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)

# The lasso keeps 19 series. The five series with the largest parameters in decreasing order are "All Employees: Trade, Transportation and Utilities", "All Employees: Non-durable Goods", "IP: Materials", "Housing Starts, West", and "CPI: Services". Respectively, their transformations are change in log, change in log, change in log, log, and change squared of log. 
# These parameters do make sense for these predictors. UNRATE is among them.

# 2.4 The Horse Race
origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results
# There are 30 years X 12 months X 3 models = 1080 forecasts. The lasso model forecasts best because it has the lowest RSME and MAE errors. The RMSE for the lasso model is 7.7% less than the RMSE for the AR(1) model.
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)
# Based on this test, I conclude that the AR(1) model and the lasso model are not equally accurate. This is because the p-value is less that 1%, so we reject the null hypothesis that both models are equally accurate.
library(ggplot2)
ggplot(data.frame(date = fm_u$date[origins], n_kept = n_kept),
       aes(date, n_kept)) +
  geom_line() +
  geom_hline(yintercept = mean(n_kept), linetype = "dashed") +
  labs(x = "Forecast origin", y = "Series kept by lasso",
       title = "Lasso: number of nonzero coefficients by training sample")
# The lasso does not keep the number of series in every training sample. The number of series first drastically increases and then drastically decreases throughout the years. This tells me that the lasso's choice of predictors is not very stable. 

# 2.5 Sparse vs Dense: Housing Starts
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")
# Lasso has less error than ridge. Ridge does so much worse for housing starts because the housing starts variables has one large coefficient, and since the ridge shrinks every coefficient towards zero, it biases the huge housing start coefficient towards zero. The lasso and AR(1) shrink a large coefficient less severely than the ridge. Since the housing starts model is a sparse model, the lasso is the forecast model most suited to this.

# 3.1 The Data
