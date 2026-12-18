import pandas as pd

# -----------------------------
# Configuration
# -----------------------------
CSV_PATH = "sota_summary_results.csv"

DATASET_ORDER = ["cifar10", "svhn", "gtsrb", "celeba"]
DATASET_NAME = {
    "cifar10": "CIFAR-10",
    "svhn": "SVHN",
    "gtsrb": "GTSRB",
    "celeba": "CelebA",
}

ATTACK_ORDER = [
    "badnet", "blended", "inputaware", "refool",
    "sig", "ssba", "trojannn", "wanet"
]
ATTACK_NAME = {
    "badnet": "BadNet",
    "blended": "Blended",
    "inputaware": "Input-Aware",
    "refool": "Refool",
    "sig": "SIG",
    "ssba": "SSBA",
    "trojannn": "TrojanNN",
    "wanet": "Wanet",
}

METHODS = ["nc", "abs", "feature", "MIST"]

# -----------------------------
# Load CSV
# -----------------------------
df = pd.read_csv(CSV_PATH)

# -----------------------------
# Sanity checks
# -----------------------------
# for m in METHODS:
#     print(m)
#     assert all(df[f"TP_{m}"] + df[f"FN_{m}"] == 10), f"{m}: TP+FN != 10"
#     assert all(df[f"TN_{m}"] + df[f"FP_{m}"] == 10), f"{m}: TN+FP != 10"

# -----------------------------
# Helper
# -----------------------------
def acc_fmt(x):
    return f"{int(round(x * 100))}\\%"

# -----------------------------
# Generate LaTeX rows
# -----------------------------
rows = []

for dataset in DATASET_ORDER:
    subset_ds = df[df["Dataset"] == dataset]
    rows.append(f"\\multirow{{8}}{{*}}{{{DATASET_NAME[dataset]}}}")

    for i, attack in enumerate(ATTACK_ORDER):
        row = []
        subset = subset_ds[subset_ds["Attack"] == attack].iloc[0]

        # Dataset column
        if i == 0:
            row.append(f"\\multirow{{8}}{{*}}{{{DATASET_NAME[dataset]}}}")
        else:
            row.append("")

        # Attack column
        row.append(ATTACK_NAME[attack])

        # Metrics
        for m in METHODS:
            tp = subset[f"TP_{m}"]
            fp = subset[f"FP_{m}"]
            fn = subset[f"FN_{m}"]
            tn = subset[f"TN_{m}"]
            acc = acc_fmt(subset[f"ACC_{m}"])

            if m == "mist":
                acc = f"\\textbf{{{acc}}}"

            row.extend([tp, fp, fn, tn, acc])

        rows.append(" & ".join(map(str, row)) + " \\\\")

    rows.append("\\midrule")

# Remove last midrule
rows = rows[:-1]

# -----------------------------
# Print full LaTeX table body
# -----------------------------
latex_body = "\n".join(rows)
print(latex_body)
