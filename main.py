import argparse
import json
from rag_pipeline import query_rag


def main():
    parser = argparse.ArgumentParser(description="Local RAG Knowledge Assistant")
    parser.add_argument("--query", "-q", help="Question to ask the knowledge base")
    parser.add_argument("--docs", default="docs", help="Directory containing .md/.txt files")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    parser.add_argument("--json", action="store_true", help="Output JSON response")
    args = parser.parse_args()

    if args.query:
        result = query_rag(args.query, docs_dir=args.docs, top_k=args.top_k)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"\nAnswer:\n{result['answer']}\n")
            if result["sources"]:
                print("Sources:")
                for src in result["sources"]:
                    print(f"  - {src['source']} (score={src['score']})")
        return

    print("Local RAG Knowledge Assistant (type 'exit' to quit)")
    while True:
        try:
            q = input("\nAsk> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        result = query_rag(q, docs_dir=args.docs, top_k=args.top_k)
        print(f"\nAnswer:\n{result['answer']}")
        if result["sources"]:
            print("Sources: " + ", ".join(f"{s['source']} ({s['score']})" for s in result["sources"]))


if __name__ == "__main__":
    main()
