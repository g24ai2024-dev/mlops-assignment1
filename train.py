import argparse
from misc import load_data, get_X_y, run_repeated_experiment
from sklearn.tree import DecisionTreeRegressor

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_runs", type=int, default=5)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    # Load dataset
    df = load_data()
    X, y = get_X_y(df)

    # Model factory (new instance each run)
    model_factory = lambda: DecisionTreeRegressor(random_state=args.random_state)

    # Run repeated experiments
    mses, avg_mse = run_repeated_experiment(
        model_factory,
        X, y,
        n_runs=args.n_runs,
        test_size=args.test_size,
        base_random_state=args.random_state,
        scale=False   # Decision Tree doesn’t need scaling
    )

    print(f"DecisionTree individual MSEs: {mses}")
    print(f"Average MSE (DecisionTree) over {args.n_runs} runs: {avg_mse:.4f}")

if __name__ == "__main__":
    main()