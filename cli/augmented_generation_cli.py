import argparse
from lib.augmented_generation import (rag_command, 
                                      summarize_command,
                                      citations_command,
                                      question_command
                                    )

def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    sum_parser = subparsers.add_parser(
        "summarize", help="Summarize search result into a paragraph"
    )
    sum_parser.add_argument("query", type=str,help="Search query")
    sum_parser.add_argument("--limit", default=5,help="Number of documents to summarize")

    citations_parser = subparsers.add_parser(
        "citations", help="Provide citations for the summary"
    )
    citations_parser.add_argument("query", type=str,help="Search query")
    citations_parser.add_argument("--limit", default=5,help="Number of result documents")

    question_parser = subparsers.add_parser(
        "question", help="User question"
    )
    question_parser.add_argument("query", type=str,help="User provided question")
    question_parser.add_argument("--limit", default=5, help="Number of result documents")
    
    args = parser.parse_args()

    match args.command:
        case "rag":
            query = args.query
            result = rag_command(query)
            if "error" in result:
                print(result["error"])
            print("Search Results:")
            for document in result["search_results"]:
                print(f"  - {document['title']}")
            print()
            print("RAG Response")
            print(result["answer"])
        case "summarize":
            query = args.query
            result = summarize_command(query)
            if "error" in result:
                print(result["error"])
            print("Search Results:")
            for document in result["search_results"]:
                print(f"  - {document['title']}")
            print()
            print("LLM Summary:")
            print(result["answer"])
        case "citations":
            query = args.query
            result = citations_command(query)
            if "error" in result:
                print(result["error"])
            for document in result["search_results"]:
                print(f"  - {document['title']}")
            print()
            print("Citations:")
            print()
            print(result["answer"])
        case "question":
            query = args.query
            result = question_command(query)
            if "error" in result:
                print(result["error"])
            print("Search Results:")
            for document in result["search_results"]:
                print(f"  - {document['title']}")
            print()
            print(result["answer"])
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()