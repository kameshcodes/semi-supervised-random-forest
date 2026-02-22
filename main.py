"""
benchmark.py - Compare RF (supervised) vs SSRF (semi-supervised).
"""

import config as cfg
from sklearn.ensemble import RandomForestClassifier
from src import (SemiSupervisedRandomForest, load_data,
                 evaluate_model, print_comparison_table)


def main():
    """
    run a benchmark comparing the supervised RF vs the semi-supervised SSRF.
    trains both models and prints a side-by-side comparison showing which one
    did better. shows accuracy, precision, recall and F1 for both.
    """
    splits = load_data(n_labeled=cfg.N_LABELED,
                       test_size=cfg.TEST_SIZE,
                       random_state=cfg.RANDOM_STATE)
    
    n_u = len(splits["X_unlabeled"])
    results = {}
    
    # 1. Random Forest with only labeled data
    print(f"\n{'='*55}")
    print(f"[1/2] Random Forest on {cfg.N_LABELED} labeled, 0 unlabeled")
    print(f"{'='*55}")
    rf = RandomForestClassifier(
        n_estimators=cfg.N_ESTIMATORS,
        random_state=cfg.RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(splits["X_labeled"], splits["y_labeled"])
    acc_rf = evaluate_model(rf, splits["X_test"], splits["y_test"],
                            name=f"Random Forest ({cfg.N_LABELED} labeled)")
    results["Random Forest (supervised)"] = acc_rf
    
    # 2. SSRF (semi-supervised)
    print(f"\n{'='*55}")
    print(f"[2/2] SSRF on {cfg.N_LABELED} labeled + {n_u} unlabeled")
    print(f"{'='*55}")
    ssrf = SemiSupervisedRandomForest(
        n_estimators=cfg.N_ESTIMATORS,
        t_start=cfg.T_START,
        t_end=cfg.T_END,
        alpha_da=cfg.ALPHA_DA,
        cooling_rate=cfg.COOLING_RATE,
        max_iter=cfg.MAX_ITER,
        random_state=cfg.RANDOM_STATE,
        verbose=True,
    )
    ssrf.fit(splits["X_labeled"], splits["y_labeled"], splits["X_unlabeled"])
    acc_ssrf = evaluate_model(ssrf, splits["X_test"], splits["y_test"],
                              name="SSRF (semi-supervised)")
    results["SSRF (semi-supervised)"] = acc_ssrf
    
    # comparison
    descriptions = [
        f"Random Forest:  {cfg.N_LABELED} labeled samples only",
        f"SSRF:    {cfg.N_LABELED} labeled + {n_u} unlabeled samples",
    ]
    print_comparison_table(results, descriptions=descriptions)


if __name__ == "__main__":
    main()
