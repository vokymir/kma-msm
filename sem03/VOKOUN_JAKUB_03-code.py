"""
KMA/MSM 2026/27 - semestrální práce 3 (zadání na odkazu)
https://github.com/zcu-sediva/MSM/tree/efb1ba00fb83747412e49ea97efb36e23f639565/ulohy/uloha3

javok@students.zcu.cz --- 30. 12. 2026

Program zkoumá vztahy a vazby v datech Wine Quality (bílé víno, n = 4898),
kde vysvětlovanou proměnnou je ordinální hodnocení quality (3 až 9) a 11
spojitých fyzikálně-chemických veličin tvoří prediktory.

Průběh výpočtu (podle bodů zadání):
  1. Načtení dat z UCI (ucimlrepo, dataset 186), ponechání bílých vín.
  2. Párové míry závislosti: Pearsonův, Spearmanův a Kendallův koeficient pro
     všech 66 dvojic, testy významnosti s Holmovou korekcí, Fisherovy intervaly
     spolehlivosti, vliv odlehlých pozorování, heatmapy a matice bodových grafů.
  3. Matice parciálních korelací (přes inverzi korelační matice), srovnání
     s párovými korelacemi, testy významnosti, heatmapy a síť parciálních vazeb.
  5. Vícerozměrný lineární regresní model: odhady parametrů s 95% intervaly,
     testy významnosti, R^2 a upravené R^2, kontrola předpokladů (Jarque–Bera,
     Breusch–Pagan, RESET, Cookova vzdálenost, leverage), robustní chyby HC3
     a diagnostické grafy.
  6. Multikolinearita: VIF, číslo podmíněnosti korelační matice prediktorů,
     propojení s párovými a parciálními korelacemi a dopad vyřazení proměnné
     s nejvyšším VIF.
  7. Výběr proměnných a srovnání modelů: kroková regrese (AIC, BIC), lasso
     a ridge s parametrem penalizace z 10násobné křížové validace na trénovacích
     datech (75 %), srovnání na testovacích datech (RMSE), regularizační cesta,
     křížová chyba a graf predikovaných proti skutečným hodnotám.

Zjištěné hodnoty se vypisují na konzoli a výsledné tabulky (CSV) i obrázky
(PNG) se ukládají do aktuálního adresáře. Text výstupů je česky, kód se drží
standardních anglických názvů.

Technická poznámka:
pro nainstalování knihoven použijte příkaz:
    `pip install -r requirements.txt`
případně použijte uv nebo pipx

Upozornění:
s částmi kódu pomáhala umělá inteligence, hlavně s vizualizačními funkcemi
a konzultací postupu; volbu metod, kontrolu a interpretaci provedl autor.
"""

import math
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from itertools import combinations
import networkx as nx
import numpy as np    
import pingouin
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.stattools import jarque_bera
from ucimlrepo import fetch_ucirepo


# ---------------------------------------------------------
# 1. Data
# ---------------------------------------------------------
def load_data():
    wine = fetch_ucirepo(id=186)
    data = wine.data.original

    # keep only white wines, then drop the colour column
    white = data[data["color"] == "white"]
    white = white.drop(columns="color")

    print("Shape:", white.shape)
    return white


# ---------------------------------------------------------
# 2. Párové míry závislosti
# ---------------------------------------------------------
def pairwise_dependence(data):
    # --- coefficients and p-values for every pair ---
    rows = []

    for first, second in combinations(data.columns, 2):
        x = data[first]
        y = data[second]

        pearson_r, pearson_p = stats.pearsonr(x, y)
        spearman_r, spearman_p = stats.spearmanr(x, y)
        kendall_r, kendall_p = stats.kendalltau(x, y)

        row = {
            "x": first,
            "y": second,
            "pearson": pearson_r,
            "p_pearson": pearson_p,
            "spearman": spearman_r,
            "p_spearman": spearman_p,
            "kendall": kendall_r,
            "p_kendall": kendall_p,
        }
        rows.append(row)

    pairs = pd.DataFrame(rows)
    difference = pairs["pearson"] - pairs["spearman"]
    pairs["diff_P_S"] = difference.abs()

    print("\nStrongest Pearson correlations:")
    print(pairs.sort_values("pearson", key=abs, ascending=False).head(10))

    print("\nBiggest differences between Pearson and Spearman:")
    print(pairs.sort_values("diff_P_S", ascending=False).head(5))

    # --- significance with Holm correction ---
    for method in ["pearson", "spearman", "kendall"]:
        p_values = pairs["p_" + method]
        significant, corrected_p, _, _ = multipletests(p_values, alpha=0.05, method="holm")

        pairs["p_" + method + "_holm"] = corrected_p
        pairs["sig_" + method] = significant

        count = pairs["sig_" + method].sum()
        print(method, ":", count, "of", len(pairs), "pairs significant")

    # --- Fisher z intervals for selected pairs ---
    selected = [
        ("alcohol", "quality"),
        ("density", "residual_sugar"),
        ("density", "alcohol"),
        ("citric_acid", "quality"),
    ]

    print("\n95% confidence intervals (Pearson):")
    for first, second in selected:
        r, p = stats.pearsonr(data[first], data[second])
        n = len(data)

        # go to z scale, add and subtract the margin, go back
        z = math.atanh(r)
        margin = 1.96 / math.sqrt(n - 3)
        low = math.tanh(z - margin)
        high = math.tanh(z + margin)

        print(f"{first} - {second}: r = {r:.3f}, interval ({low:.3f}, {high:.3f})")

    # --- heatmaps ---
    plt.figure(figsize=(24, 7))

    plt.subplot(1, 3, 1)
    sns.heatmap(data.corr(method="pearson"), vmin=-1, vmax=1,
                cmap="coolwarm", annot=True, fmt=".2f")
    plt.title("Pearson")

    plt.subplot(1, 3, 2)
    sns.heatmap(data.corr(method="spearman"), vmin=-1, vmax=1,
                cmap="coolwarm", annot=True, fmt=".2f")
    plt.title("Spearman")

    plt.subplot(1, 3, 3)
    sns.heatmap(data.corr(method="kendall"), vmin=-1, vmax=1,
                cmap="coolwarm", annot=True, fmt=".2f")
    plt.title("Kendall")

    plt.tight_layout()
    plt.savefig("correlations.png", dpi=150)
    plt.show()

    # --- which properties are most related to quality? ---
    with_quality = pairs[pairs["y"] == "quality"]
    with_quality = with_quality.sort_values("spearman", key=abs, ascending=False)

    print("\nRelation to quality (strongest first):")
    print(with_quality[["x", "pearson", "spearman", "kendall"]])

    # --- influence of outliers ---
    # remove the top 1 % of each of the two variables and compare
    checked = [
        ("alcohol", "density"),
        ("residual_sugar", "density"),
    ]

    print("\nInfluence of outliers:")
    for first, second in checked:
        first_limit = data[first].quantile(0.99)
        second_limit = data[second].quantile(0.99)

        trimmed = data[data[first] <= first_limit]
        trimmed = trimmed[trimmed[second] <= second_limit]

        print("\n" + first, "-", second, "| removed rows:", len(data) - len(trimmed))

        for method in ["pearson", "spearman", "kendall"]:
            before = data[first].corr(data[second], method=method)
            after = trimmed[first].corr(trimmed[second], method=method)
            print(f"  {method}: all = {before:.3f}, without extremes = {after:.3f}")

    # --- scatter plot matrix of the most interesting variables ---
    columns = ["alcohol", "density", "residual_sugar", "volatile_acidity", "quality"]

    sns.pairplot(data[columns], corner=True, plot_kws={"s": 8, "alpha": 0.3})
    plt.savefig("scatter_matrix.png", dpi=150)
    plt.show()

    pairs.to_csv("correlation_pairs.csv", index=False)
    return pairs


# ---------------------------------------------------------
# 3. Parciální korelace
# ---------------------------------------------------------
def partial_correlation(data):
    pearson = data.corr(method="pearson")
    partial = data.pcorr()          # each pair with all other columns held fixed

    n = len(data)
    controls = len(data.columns) - 2
    degrees = n - 2 - controls

    # --- compare pairwise and partial for every pair ---
    rows = []
    for first, second in combinations(data.columns, 2):
        r_pair = pearson.loc[first, second]
        r_partial = partial.loc[first, second]

        # t-test of H0: partial correlation = 0
        t = r_partial * math.sqrt(degrees / (1 - r_partial ** 2))
        p_value = 2 * stats.t.sf(abs(t), degrees)

        row = {
            "x": first,
            "y": second,
            "pearson": r_pair,
            "partial": r_partial,
            "change": abs(r_partial - r_pair),
            "sign_flip": r_pair * r_partial < 0,
            "p_partial": p_value,
        }
        rows.append(row)

    results = pd.DataFrame(rows)

    significant, corrected_p, _, _ = multipletests(results["p_partial"], alpha=0.05, method="holm")
    results["p_partial_holm"] = corrected_p
    results["significant"] = significant

    print("\nBiggest changes after removing the other variables:")
    print(results.sort_values("change", ascending=False).head(10).to_string(index=False))

    print("\nPairs involving quality:")
    quality_rows = results[results["y"] == "quality"]
    print(quality_rows.sort_values("change", ascending=False).to_string(index=False))

    # --- two heatmaps side by side ---
    plt.figure(figsize=(20, 8))

    plt.subplot(1, 2, 1)
    sns.heatmap(pearson, vmin=-1, vmax=1, cmap="coolwarm", annot=True, fmt=".2f")
    plt.title("Pairwise (Pearson)")

    plt.subplot(1, 2, 2)
    sns.heatmap(partial, vmin=-1, vmax=1, cmap="coolwarm", annot=True, fmt=".2f")
    plt.title("Partial")

    plt.tight_layout()
    plt.savefig("partial_heatmaps.png", dpi=150)
    plt.show()

    # --- network of the stronger partial links ---
    graph = nx.Graph()
    graph.add_nodes_from(data.columns)

    for row in rows:
        if abs(row["partial"]) >= 0.15:
            graph.add_edge(row["x"], row["y"], value=row["partial"])

    colors = []
    widths = []
    for first, second in graph.edges():
        value = graph[first][second]["value"]
        if value > 0:
            colors.append("red")
        else:
            colors.append("blue")
        widths.append(6 * abs(value))

    plt.figure(figsize=(10, 10))
    nx.draw_networkx(graph, pos=nx.circular_layout(graph), edge_color=colors,
                     width=widths, node_color="lightgray", node_size=600, font_size=9)
    plt.title("Partial correlations with |r| >= 0.15 (red +, blue -)")
    plt.axis("off")
    plt.savefig("partial_network.png", dpi=150)
    plt.show()

    results.to_csv("partial_correlations.csv", index=False)
    return results

# ---------------------------------------------------------
# 5. Vícerozměrný regresní model
# ---------------------------------------------------------
def regression_model(data):
    y = data["quality"]
    X = data.drop(columns="quality")
    X = sm.add_constant(X)          # adds the intercept column

    model = sm.OLS(y, X).fit()
    print(model.summary())

    # --- coefficient table ---
    intervals = model.conf_int(alpha=0.05)

    table = pd.DataFrame()
    table["estimate"] = model.params
    table["ci_low"] = intervals[0]
    table["ci_high"] = intervals[1]
    table["p_value"] = model.pvalues
    # effect of a change by one standard deviation, to compare predictors
    table["effect_of_1_sd"] = model.params * X.std()

    print("\nCoefficients:")
    print(table.to_string())
    table.to_csv("regression_coefficients.csv")

    print("\nR2:", round(model.rsquared, 3))
    print("Adjusted R2:", round(model.rsquared_adj, 3))

    # --- tests of assumptions ---
    residuals = model.resid
    fitted = model.fittedvalues

    jb_stat, jb_p, skew, kurtosis = jarque_bera(residuals)
    print("\nNormality (Jarque-Bera) p =", jb_p, "| skew =", round(skew, 3), "| kurtosis =", round(kurtosis, 3))

    bp_stat, bp_p, f_stat, f_p = het_breuschpagan(residuals, X)
    print("Homoskedasticity (Breusch-Pagan) p =", bp_p)

    reset = linear_reset(model, power=2, use_f=True)
    print("Linearity (RESET) p =", float(reset.pvalue))

    # standard errors that stay valid with non-constant variance
    robust = model.get_robustcov_results(cov_type="HC3")
    print("\nSame model with robust (HC3) standard errors:")
    print(robust.summary().tables[1])

    # --- influential observations ---
    influence = model.get_influence()

    points = pd.DataFrame(index=data.index)
    points["leverage"] = influence.hat_matrix_diag
    points["cooks_distance"] = influence.cooks_distance[0]
    points["standardized_residual"] = influence.resid_studentized_internal

    n = len(data)
    parameters = len(model.params)
    cooks_limit = 4 / n
    leverage_limit = 2 * parameters / n

    influential = points[points["cooks_distance"] > cooks_limit]
    print("\nCook's distance above 4/n:", len(influential))
    print("Leverage above 2p/n:", (points["leverage"] > leverage_limit).sum())

    print("\nMost influential wines:")
    top = points.sort_values("cooks_distance", ascending=False).head(5)
    print(top.to_string())
    print(data.loc[top.index].to_string())

    # how much do coefficients change without the 5 most influential wines?
    smaller_model = sm.OLS(y.drop(top.index), X.drop(top.index)).fit()
    comparison = pd.DataFrame()
    comparison["all_data"] = model.params
    comparison["without_top_5"] = smaller_model.params
    print("\nSensitivity to the 5 most influential wines:")
    print(comparison.to_string())

    # --- diagnostic plots ---
    plt.figure(figsize=(14, 10))

    plt.subplot(2, 2, 1)
    sns.regplot(x=fitted, y=residuals, lowess=True,
                scatter_kws={"s": 8, "alpha": 0.3}, line_kws={"color": "red"})
    plt.xlabel("Fitted values")
    plt.ylabel("Residuals")
    plt.title("Residuals vs fitted")

    plt.subplot(2, 2, 2)
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title("Q-Q plot of residuals")

    plt.subplot(2, 2, 3)
    plt.scatter(points["leverage"], points["standardized_residual"], s=8, alpha=0.3)
    plt.axvline(leverage_limit, color="red", linestyle="--")
    plt.xlabel("Leverage")
    plt.ylabel("Standardized residual")
    plt.title("Leverage vs residuals")

    plt.subplot(2, 2, 4)
    plt.scatter(range(n), points["cooks_distance"], s=8)
    plt.axhline(cooks_limit, color="red", linestyle="--")
    plt.xlabel("Observation")
    plt.ylabel("Cook's distance")
    plt.title("Cook's distance")

    plt.tight_layout()
    plt.savefig("regression_diagnostics.png", dpi=150)
    plt.show()

    # --- linearity: one plot per predictor ---
    figure = plt.figure(figsize=(14, 18))
    sm.graphics.plot_partregress_grid(model, fig=figure)
    plt.savefig("partial_regression.png", dpi=150)
    plt.show()

    return model

# ---------------------------------------------------------
# 6. Multikolinearita
# ---------------------------------------------------------
def multicollinearity(data):
    predictors = data.drop(columns="quality")
    names = list(predictors.columns)

    # --- VIF: predict each predictor from all the others ---
    rows = []
    for name in names:
        target = predictors[name]
        others = sm.add_constant(predictors.drop(columns=name))
        r2 = sm.OLS(target, others).fit().rsquared
        vif = 1 / (1 - r2)

        row = {
            "predictor": name,
            "r2_from_others": r2,
            "VIF": vif,
            "std_error_inflation": math.sqrt(vif),
        }
        rows.append(row)

    vif_table = pd.DataFrame(rows).sort_values("VIF", ascending=False)
    print("\nVIF:")
    print(vif_table.to_string(index=False))

    # --- condition number (of the standardised predictors) ---
    matrix = predictors.corr()
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)    # sorted from smallest

    condition_number = math.sqrt(max(eigenvalues) / min(eigenvalues))
    print("\nEigenvalues:", eigenvalues.round(4))
    print("Condition number:", round(condition_number, 2))

    # which predictors form the thinnest direction of the data cloud?
    directions = pd.DataFrame(eigenvectors, index=names)
    print("\nWeights in the direction with the smallest eigenvalue:")
    print(directions[0].sort_values(key=abs, ascending=False).round(2))

    # --- link to points 2 and 3 ---
    partial = data.pcorr()

    print("\nStrongly correlated predictors (|r| > 0.5):")
    for first, second in combinations(names, 2):
        r_pair = matrix.loc[first, second]
        if abs(r_pair) > 0.5:
            r_partial = partial.loc[first, second]
            print(f"  {first} - {second}: pairwise = {r_pair:.2f}, partial = {r_partial:.2f}")

    # --- impact on estimates: refit without the worst predictor ---
    worst = vif_table["predictor"].iloc[0]
    y = data["quality"]

    full = sm.OLS(y, sm.add_constant(predictors)).fit()
    reduced = sm.OLS(y, sm.add_constant(predictors.drop(columns=worst))).fit()

    comparison = pd.DataFrame()
    comparison["coef_full"] = full.params
    comparison["coef_without"] = reduced.params
    comparison["se_full"] = full.bse
    comparison["se_without"] = reduced.bse

    print("\nModel with and without", worst)
    print(comparison.to_string())
    print("Adjusted R2:", round(full.rsquared_adj, 4), "->", round(reduced.rsquared_adj, 4))

    # --- plots ---
    plt.figure(figsize=(18, 7))

    plt.subplot(1, 2, 1)
    sns.heatmap(matrix, vmin=-1, vmax=1, cmap="coolwarm", annot=True, fmt=".2f")
    plt.title("Correlation matrix of predictors")

    plt.subplot(1, 2, 2)
    plt.barh(vif_table["predictor"], vif_table["VIF"])
    plt.axvline(5, color="orange", linestyle="--")
    plt.axvline(10, color="red", linestyle="--")
    plt.gca().invert_yaxis()
    plt.title("VIF")

    plt.tight_layout()
    plt.savefig("multicollinearity.png", dpi=150)
    plt.show()

    vif_table.to_csv("vif.csv", index=False)
    return vif_table

# ---------------------------------------------------------
# 7. Výběr proměnných a srovnání modelů
# ---------------------------------------------------------
def variable_selection(data):
    # identical rows could land in both train and test, so remove them
    data = data.drop_duplicates()

    y = data["quality"]
    X = data.drop(columns="quality")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=2026)
    names = list(X.columns)
    n = len(y_train)

    # --- stepwise regression ---
    def fit_ols(columns):
        design = X_train[columns].copy()
        design.insert(0, "const", 1.0)
        return sm.OLS(y_train, design).fit()

    def stepwise(criterion):          # "aic" or "bic"
        chosen = []
        best_score = getattr(fit_ols(chosen), criterion)

        while True:
            best_columns = None
            for name in names:
                if name in chosen:
                    columns = [other for other in chosen if other != name]   # try removing
                else:
                    columns = chosen + [name]                                # try adding

                score = getattr(fit_ols(columns), criterion)
                if score < best_score:
                    best_score = score
                    best_columns = columns

            if best_columns is None:        # no step helps any more
                return chosen
            chosen = best_columns

    # --- lasso and ridge, penalty chosen by cross-validation ---
    folds = KFold(n_splits=10, shuffle=True, random_state=2026)

    lasso_alphas = [10 ** (i / 10) for i in range(-40, 1)]    # 0.0001 ... 1
    ridge_alphas = [10 ** (i / 10) for i in range(-20, 41)]   # 0.01 ... 10000

    def search(model, parameter, alphas):
        pipeline = make_pipeline(StandardScaler(), model)
        grid = GridSearchCV(pipeline, {parameter: alphas}, cv=folds,
                            scoring="neg_root_mean_squared_error")
        grid.fit(X_train, y_train)
        return grid

    lasso = search(Lasso(max_iter=10000), "lasso__alpha", lasso_alphas)
    ridge = search(Ridge(), "ridge__alpha", ridge_alphas)

    def cv_table(grid, parameter):
        table = pd.DataFrame()
        table["alpha"] = [float(a) for a in grid.cv_results_["param_" + parameter]]
        table["rmse"] = -grid.cv_results_["mean_test_score"]
        table["std_error"] = grid.cv_results_["std_test_score"] / math.sqrt(10)
        return table

    lasso_cv = cv_table(lasso, "lasso__alpha")
    ridge_cv = cv_table(ridge, "ridge__alpha")

    # one-standard-error rule: the simplest lasso that is nearly as good as the best
    best_row = lasso_cv.loc[lasso_cv["rmse"].idxmin()]
    limit = best_row["rmse"] + best_row["std_error"]
    simple_alpha = lasso_cv[lasso_cv["rmse"] <= limit]["alpha"].max()

    lasso_simple = make_pipeline(StandardScaler(), Lasso(alpha=simple_alpha, max_iter=10000))
    lasso_simple.fit(X_train, y_train)

    # --- compare all models with the same formulas ---
    results = []
    predictions = {}

    def evaluate(label, train_prediction, test_prediction, variables, parameters):
        rss = ((y_train - train_prediction) ** 2).sum()
        tss = ((y_train - y_train.mean()) ** 2).sum()
        r2 = 1 - rss / tss

        row = {
            "model": label,
            "variables": variables,
            "R2_adj": 1 - (1 - r2) * (n - 1) / (n - parameters),
            "AIC": n * math.log(rss / n) + 2 * parameters,
            "BIC": n * math.log(rss / n) + math.log(n) * parameters,
            "test_RMSE": math.sqrt(((y_test - test_prediction) ** 2).mean()),
        }
        results.append(row)
        predictions[label] = test_prediction

    for label, columns in [("full", names),
                           ("stepwise AIC", stepwise("aic")),
                           ("stepwise BIC", stepwise("bic"))]:
        model = fit_ols(columns)
        design = X_test[columns].copy()
        design.insert(0, "const", 1.0)
        evaluate(label, model.fittedvalues, model.predict(design), len(columns), len(columns) + 1)
        print("\n" + label, "uses:", columns)

    coefficients = pd.DataFrame(index=names)

    for label, model in [("lasso CV", lasso.best_estimator_), ("lasso 1-SE", lasso_simple)]:
        coefficients[label] = model[-1].coef_
        used = (coefficients[label] != 0).sum()
        evaluate(label, model.predict(X_train), model.predict(X_test), used, used + 1)

    # ridge keeps every variable, so we count its "effective" number of parameters
    scaled_train = pd.DataFrame(StandardScaler().fit_transform(X_train), columns=names)
    singular_values = np.linalg.svd(scaled_train, compute_uv=False)
    ridge_alpha = ridge.best_params_["ridge__alpha"]
    effective = 1 + sum(d ** 2 / (d ** 2 + ridge_alpha) for d in singular_values)

    coefficients["ridge CV"] = ridge.best_estimator_[-1].coef_
    evaluate("ridge CV", ridge.predict(X_train), ridge.predict(X_test), len(names), effective)

    table = pd.DataFrame(results)
    print("\nComparison:")
    print(table.to_string(index=False))
    print("\nStandardised coefficients:")
    print(coefficients.round(3).to_string())
    print("\nalpha: lasso CV =", lasso.best_params_["lasso__alpha"],
          "| lasso 1-SE =", simple_alpha, "| ridge =", ridge_alpha)

    # --- plot 1: lasso regularisation path ---
    path = []
    for alpha in lasso_alphas:
        model = Lasso(alpha=alpha, max_iter=10000).fit(scaled_train, y_train)
        path.append(model.coef_)
    path = pd.DataFrame(path, columns=names, index=lasso_alphas)

    path.plot(figsize=(10, 6), logx=True)
    plt.axvline(lasso.best_params_["lasso__alpha"], color="black", linestyle="--")
    plt.axvline(simple_alpha, color="gray", linestyle=":")
    plt.xlabel("alpha")
    plt.ylabel("standardised coefficient")
    plt.title("Lasso regularisation path")
    plt.savefig("lasso_path.png", dpi=150)
    plt.show()

    # --- plot 2: cross-validation error ---
    plt.figure(figsize=(14, 5))
    for position, label, cv in [(1, "Lasso", lasso_cv), (2, "Ridge", ridge_cv)]:
        plt.subplot(1, 2, position)
        plt.errorbar(cv["alpha"], cv["rmse"], yerr=cv["std_error"])
        plt.xscale("log")
        plt.xlabel("alpha")
        plt.ylabel("CV RMSE")
        plt.title(label)
    plt.tight_layout()
    plt.savefig("cv_error.png", dpi=150)
    plt.show()

    # --- plot 3: predicted vs actual on test data ---
    plt.figure(figsize=(15, 9))
    position = 1
    for label, prediction in predictions.items():
        plt.subplot(2, 3, position)
        plt.scatter(y_test, prediction, s=8, alpha=0.3)
        plt.plot([3, 9], [3, 9], color="red")
        plt.xlabel("actual")
        plt.ylabel("predicted")
        plt.title(label)
        position = position + 1
    plt.tight_layout()
    plt.savefig("predicted_vs_actual.png", dpi=150)
    plt.show()

    table.to_csv("model_comparison.csv", index=False)
    return table

# ---------------------------------------------------------
# Run
# ---------------------------------------------------------
white = load_data()
pairs = pairwise_dependence(white)
partial = partial_correlation(white)
model = regression_model(white)
vif_table = multicollinearity(white)
comparison = variable_selection(white)
