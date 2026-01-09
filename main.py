from experiments.run_experiment import run_all_experiments


def main():
    print("=" * 60)
    print("TEXT CLASSIFICATION USING BIO-INSPIRED OPTIMIZATION")
    print("=" * 60)

    run_all_experiments()

    print("\nAll experiments completed successfully.")
    print("Results saved in: results/accuracy_results.csv")


if __name__ == "__main__":
    main()