import pandas as pd
import optuna
from scipy import stats
info_str_path = "optuna"

study = optuna.load_study(
    # study_name="single_task_study_hateful_memes_20251026-125514",
    study_name="multi_task_study_20251004-131802",
    storage="sqlite:///multi_task_optim.db"
)

params = ["num_coattn_layers", "t_center", "t_spread", "v_center", "v_spread" ]

for obj in [0,1]:
    for param in params:
        print(f"Analyzing parameter: {param}\n\n{'-'*40}")
        # Get trial data
        trials = study.trials
        data = []

        for trial in trials:
            if trial.state == optuna.trial.TrialState.COMPLETE:
                data.append({
                    "num_layers": trial.params[param],
                    "accuracy": trial.values[obj],
                    "trial_id": trial.number
                })

        df = pd.DataFrame(data)

        # Statistics per layer count
        stats_df = df.groupby("num_layers")["accuracy"].agg(["mean", "std", "count", "min", "max"])
        print(stats_df)
        print()

        # Correlation with p-value
        corr, p_value = stats.spearmanr(df['num_layers'], df['accuracy'])
        print(f"Correlation: {corr:.3f}, p-value: {p_value:.4f}")
        print()

        # ANOVA: Are there significant differences between layer counts?
        groups = [group['accuracy'].values for name, group in df.groupby('num_layers')]
        f_stat, p_anova = stats.f_oneway(*groups)
        print(f"ANOVA F-statistic: {f_stat:.3f}, p-value: {p_anova:.4f}")
        print()

        # If non-normal data, use Kruskal-Wallis (non-parametric)
        h_stat, p_kw = stats.kruskal(*groups)
        print(f"Kruskal-Wallis H-statistic: {h_stat:.3f}, p-value: {p_kw:.4f}")


        info_str = f"""
        Summary for parameter: {param}, obj index: {obj}
        Correlation between {param} and accuracy: {corr:.3f} (p-value: {p_value:.4f})
        ANOVA F-statistic: {f_stat:.3f} (p-value: {p_anova:.4f})
        Kruskal-Wallis H-statistic: {h_stat:.3f} (p-value: {p_kw:.4f})
        {'-'*25}
        \n
        """

        with open(f"{info_str_path}/param_analysis.txt", "a") as f:
            f.write(info_str)