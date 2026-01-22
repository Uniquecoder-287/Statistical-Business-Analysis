import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm

# Set visual style
sns.set_theme(style="whitegrid")

# 1. LOAD DATA
df = pd.read_csv('data/sales_data.csv')

# --- DAY 1: DESCRIPTIVE STATISTICS ---
print("--- DAY 1: DESCRIPTIVE STATISTICS ---")
desc_stats = df[['Quantity', 'Price', 'Total_Sales']].describe()
print(desc_stats)
print("\nMode of Total Sales:", df['Total_Sales'].mode()[0])

# --- DAY 2: DATA DISTRIBUTION ANALYSIS ---
print("\n--- DAY 2: DISTRIBUTION ANALYSIS ---")
plt.figure(figsize=(12, 5))

# Histogram
plt.subplot(1, 2, 1)
sns.histplot(df['Total_Sales'], kde=True, color='teal')
plt.title('Sales Distribution')

# Boxplot to see outliers
plt.subplot(1, 2, 2)
sns.boxplot(x=df['Total_Sales'], color='salmon')
plt.title('Sales Spread & Outliers')
plt.show()

# Normality Test
shapiro_test = stats.shapiro(df['Total_Sales'])
print(f"Shapiro-Wilk Normality Test: Statistic={shapiro_test.statistic:.4f}, p-value={shapiro_test.pvalue:.4f}")

# --- DAY 3: CORRELATION ANALYSIS ---
print("\n--- DAY 3: CORRELATION ANALYSIS ---")
corr_matrix = df[['Quantity', 'Price', 'Total_Sales']].corr()
print("Correlation Matrix:\n", corr_matrix)

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')
plt.show()

# --- DAY 4: HYPOTHESIS TESTING (3 TESTS) ---
print("\n--- DAY 4: HYPOTHESIS TESTING ---")
results_log = []

# Test 1: T-test comparing sales between North and South regions
north = df[df['Region'] == 'North']['Total_Sales']
south = df[df['Region'] == 'South']['Total_Sales']
t_stat, p_t = stats.ttest_ind(north, south)
results_log.append(f"Test 1 (North vs South Sales): p-value = {p_t:.4f}")

# Test 2: ANOVA (Comparing sales across all regions)
regions = [group['Total_Sales'].values for name, group in df.groupby('Region')]
f_stat, p_a = stats.f_oneway(*regions)
results_log.append(f"Test 2 (ANOVA - All Regions): p-value = {p_a:.4f}")

# Test 3: Correlation Significance (Price vs Total_Sales)
r, p_c = stats.pearsonr(df['Price'], df['Total_Sales'])
results_log.append(f"Test 3 (Price vs Sales Correlation): p-value = {p_c:.4f}")

for res in results_log: print(res)

# --- DAY 5: CONFIDENCE INTERVALS ---
print("\n--- DAY 5: CONFIDENCE INTERVALS ---")
mean_sales = df['Total_Sales'].mean()
sem = stats.sem(df['Total_Sales'])
ci_95 = stats.t.interval(0.95, len(df['Total_Sales'])-1, loc=mean_sales, scale=sem)
print(f"95% Confidence Interval for Average Sales: {ci_95}")

# --- DAY 6: REGRESSION ANALYSIS ---
print("\n--- DAY 6: REGRESSION ANALYSIS ---")
X = df['Price'] 
y = df['Total_Sales']
X = sm.add_constant(X) # Intercept

model = sm.OLS(y, X).fit()
print(model.summary())

# Plotting Regression
plt.figure(figsize=(10, 6))
sns.regplot(x='Price', y='Total_Sales', data=df, line_kws={"color": "red"})
plt.title('Regression: Price vs. Total Sales')
plt.show()

# --- DAY 7: EXPORT RESULTS ---
with open('hypothesis_tests_results.txt', 'w') as f:
    f.write("STATISTICAL ANALYSIS RESULTS\n")
    f.write("============================\n")
    for res in results_log:
        f.write(res + "\n")
    f.write(f"\nAverage Sales: ${mean_sales:.2f}\n")
    f.write(f"95% CI: {ci_95}\n")
    f.write(f"R-squared: {model.rsquared:.4f}")

print("\n--- SUCCESS: Files generated! ---")