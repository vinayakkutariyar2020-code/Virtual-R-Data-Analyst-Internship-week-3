# Week 3 Task: Statistical Analysis and Predictive Modeling using R
# Dataset: mtcars (publicly available dataset included with R)
# Objective: statistical analysis + multiple linear regression + 5-fold CV + diagnostics

# 1. Dataset identification and preparation
data(mtcars)
df <- mtcars
df$am_label <- factor(df$am, levels = c(0, 1),
                      labels = c("Automatic", "Manual"))

str(df)
summary(df)

# 2. Exploratory statistical analysis
# Correlation between fuel economy and vehicle weight
cor.test(df$mpg, df$wt, method = "pearson")

# Normality check for the response
shapiro.test(df$mpg)

# Compare MPG between automatic and manual transmissions
t.test(mpg ~ am_label, data = df)

# 3. Predictive model
# Response: mpg
# Predictors: wt, hp, am
model <- lm(mpg ~ wt + hp + am, data = df)
summary(model)

# 4. Model diagnostics
par(mfrow = c(2, 2))
plot(model)
par(mfrow = c(1, 1))

# Residual normality
shapiro.test(residuals(model))

# Optional multicollinearity check without extra packages
vif_wt <- 1 / (1 - summary(lm(wt ~ hp + am, data = df))$r.squared)
vif_hp <- 1 / (1 - summary(lm(hp ~ wt + am, data = df))$r.squared)
vif_am <- 1 / (1 - summary(lm(am ~ wt + hp, data = df))$r.squared)
c(wt = vif_wt, hp = vif_hp, am = vif_am)

# 5. Five-fold cross-validation
set.seed(42)
k <- 5
fold_id <- sample(rep(1:k, length.out = nrow(df)))
cv_results <- data.frame(Fold = integer(),
                         R2 = numeric(),
                         RMSE = numeric(),
                         MAE = numeric())

for (i in 1:k) {
  train <- df[fold_id != i, ]
  test  <- df[fold_id == i, ]

  fit <- lm(mpg ~ wt + hp + am, data = train)
  pred <- predict(fit, newdata = test)

  r2 <- 1 - sum((test$mpg - pred)^2) /
        sum((test$mpg - mean(test$mpg))^2)
  rmse <- sqrt(mean((test$mpg - pred)^2))
  mae <- mean(abs(test$mpg - pred))

  cv_results <- rbind(cv_results,
                      data.frame(Fold = i, R2 = r2,
                                 RMSE = rmse, MAE = mae))
}

print(cv_results)
print(colMeans(cv_results[, c("R2", "RMSE", "MAE")]))

# 6. Visual relationship
plot(df$wt, df$mpg,
     xlab = "Weight (1000 lbs)",
     ylab = "Miles per gallon (mpg)",
     main = "MPG vs Vehicle Weight",
     pch = 19)
abline(lm(mpg ~ wt, data = df), lwd = 2)

# 7. Example prediction
new_car <- data.frame(wt = 3.0, hp = 150, am = 1)
predict(model, newdata = new_car, interval = "prediction")
