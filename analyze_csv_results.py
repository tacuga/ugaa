import os
import glob
import pandas as pd
import numpy as np

def bootstrap_ci(data, n_bootstrap=10000, ci=95):
    boot_means = []
    n = len(data)

    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=n, replace=True)
        boot_means.append(np.mean(sample))

    lower = np.percentile(boot_means, (100 - ci) / 2)
    upper = np.percentile(boot_means, 100 - (100 - ci) / 2)
    mean = np.mean(data)

    return mean, (upper - lower) / 2


def process_folder(folder_path="csv_inference_results"):
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))

    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        method_name = os.path.splitext(os.path.basename(csv_file))[0]

        print(method_name)

        for metric in ["dsc", "jsc", "hd95"]:
            mean, ci_half_width = bootstrap_ci(df[metric].values)
            print(f"{metric} : {mean:.3f} +/- {ci_half_width:.3f}")

        print("\n")


if __name__ == "__main__":
    process_folder()

