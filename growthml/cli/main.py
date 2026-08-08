import argparse
import sys
import pandas as pd

from growthml.data.generators import generate_churn_dataset, generate_lead_dataset
from growthml.churn import ChurnClassifier
from growthml.propensity import PropensityScorer

def main():
    parser = argparse.ArgumentParser(description="GrowthML CLI: Predictive growth models & causal inference framework.")
    subparsers = parser.add_subparsers(dest="command", help="Sub-command help")
    
    # generate-data command
    data_parser = subparsers.add_parser("generate-data", help="Generate synthetic benchmark growth datasets")
    data_parser.add_argument("--type", choices=["churn", "lead"], default="churn", help="Dataset type")
    data_parser.add_argument("--out", default="growth_dataset.csv", help="Output CSV path")
    
    # train command
    train_parser = subparsers.add_parser("train", help="Train growth ML model")
    train_parser.add_argument("--model", choices=["churn", "propensity"], required=True, help="Model family")
    train_parser.add_argument("--data", required=True, help="Input CSV path")
    train_parser.add_argument("--target", required=True, help="Target column name")
    
    args = parser.parse_args()
    
    if args.command == "generate-data":
        if args.type == "churn":
            df = generate_churn_dataset(n_users=1000)
        else:
            df = generate_lead_dataset(n_leads=1000)
        df.to_csv(args.out, index=False)
        print(f"Successfully generated {args.type} dataset with {len(df)} rows -> {args.out}")
        
    elif args.command == "train":
        df = pd.read_csv(args.data)
        y = df[args.target]
        X = df.drop(columns=[args.target, "user_id", "lead_id", "customer_id"], errors="ignore")
        X = pd.get_dummies(X, drop_first=True)
        
        if args.model == "churn":
            clf = ChurnClassifier()
            clf.fit(X, y)
            metrics = clf.evaluate(X, y)
            print(f"=== Churn Model Training Complete ===")
            print(f"ROC-AUC: {metrics['roc_auc']} | Precision: {metrics['precision']} | Recall: {metrics['recall']}")
            print("\nFeature Importances:")
            print(clf.get_feature_importances())
        elif args.model == "propensity":
            scorer = PropensityScorer()
            scorer.fit(X, y)
            decile_tbl = scorer.compute_decile_lift_table(X, y)
            print(f"=== Propensity Model Training Complete ===")
            print(decile_tbl)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
