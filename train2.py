import argparse
from misc import load_data, get_X_y, run_repeated_experiment
from sklearn.kernel_ridge import KernelRidge

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_runs", type=int, default=5)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--kernel", type=str, default="rbf")
    args = parser.parse_args()

    # Load dataset
    df = load_data()
    X, y = get_X_y(df)

    # Kernel Ridge factory
    model_factory = lambda: KernelRidge(alpha=args.alpha, kernel=args.kernel)

    # Run repeated experiments (with scaling this time!)
    mses, avg_mse = run_repeated_experiment(
        model_factory,
        X, y,
        n_runs=args.n_runs,
        test_size=args.test_size,
        base_random_state=args.random_state,
        scale=True   # important for Kernel methods
    )

    print(f"KernelRidge individual MSEs: {mses}")
    print(f"Average MSE (KernelRidge) over {args.n_runs} runs: {avg_mse:.4f}")

if __name__ == "__main__":
    main()