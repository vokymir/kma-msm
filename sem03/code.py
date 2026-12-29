import math
from itertools import combinations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests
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
# Run
# ---------------------------------------------------------
white = load_data()
pairs = pairwise_dependence(white)
