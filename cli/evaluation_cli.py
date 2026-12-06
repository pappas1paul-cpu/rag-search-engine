import argparse
import json
from lib.hybrid_search import(
    rrf_search_command
)
from lib.search_utils import (
                GoldenDataset,
                GOLDEN_DATASET_PATH,
                load_golden_dataset,
                GoldenTestCase)


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit

    g_set:GoldenDataset=load_golden_dataset() 
    

    print(f"k={limit}")

    for test_case in g_set["test_cases"]:
        query = test_case["query"]
        total_retrieved_full = rrf_search_command(query,k=60,limit=limit,rerank_method=None)
        relevant_retrieved = test_case["relevant_docs"]
        total_retrieved = [result['title'] for result in total_retrieved_full["results"]]
        relevant = [doc for doc in relevant_retrieved if doc in total_retrieved]
        precision = (len(relevant) / len(total_retrieved))
        recall = (len(relevant) / len(relevant_retrieved))
        f1 = 2 * (precision * recall) / (precision + recall)
        print()
        print()
        print(f"- Query: {query}")
        print(f"  -  Precision@{limit}: {precision:.4f}")
        print(f"  -  Recall@{limit}: {recall:.4f}")
        print(f"  -  F1 Score: {f1:.4f}")
        print(f"  -  Retrieved: {", ".join(total_retrieved)}")
        print(f"  -  Relevant: {", ".join(relevant_retrieved)}")

if __name__ == "__main__":
    main()

