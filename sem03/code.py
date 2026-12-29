import math
from itertools import combinations
import networkx as nx
import pingouin   # adds data.pcorr()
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
# Run
# ---------------------------------------------------------
white = load_data()
pairs = pairwise_dependence(white)
partial = partial_correlation(white)
