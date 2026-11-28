"""CLI: ingest every .md file of a directory into the SQLite store."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.chunk import chunks
from rag.embed import TfIdf
from rag.store import Store


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rag.ingest")
    parser.add_argument("docs_dir", help="directory with .md files")
    parser.add_argument("db", help="path to the SQLite database")
    args = parser.parse_args(argv)

    pairs = []
    for path in sorted(Path(args.docs_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        pairs.extend((path.name, piece) for piece in chunks(text))
    if not pairs:
        sys.exit(f"no .md text found in {args.docs_dir}")

    # IDF is fitted on the same chunk texts the API refits from the DB at startup,
    # so query vectors and stored vectors share one vocabulary.
    tfidf = TfIdf().fit(text for _, text in pairs)
    store = Store(args.db)
    store.add(pairs, (tfidf.transform(text) for _, text in pairs))
    store.close()

    files = len({doc_id for doc_id, _ in pairs})
    print(f"ingested {len(pairs)} chunks from {files} files into {args.db}")


if __name__ == "__main__":
    main()
