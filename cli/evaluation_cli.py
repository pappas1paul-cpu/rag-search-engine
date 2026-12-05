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

    for test_case in g_set["test_cases"]:
        query = test_case["query"]
        relevant_retrieved = test_case["relevant_docs"]
        total_retrieved = rrf_search_command(query,k=60,limit=limit)
        


    

if __name__ == "__main__":
    main()

