#!/usr/bin/env python3
"""Score the AgroCamping RAG against eval/questions.jsonl.

Modes:
  --demo    built-in synthetic corpus + local TF-IDF; needs no rag package
  default   real retriever built from rag.store and rag.embed.TfIdf

Metric: a question passes when the expected source file appears in the top-3
fragments AND at least one expected keyword appears in the text of the top-3.
"""

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUESTIONS_PATH = HERE / "questions.jsonl"

# -I drops the script directory from sys.path; put it back. Scores must import
# `rag`, which every caller's prompt places at eval/../rag, so the repo root
# (HERE.parent) is the import base. HERE itself lets a flat rag.py sit beside
# this script.
for _path in (str(HERE.parent), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
TOP_K = 3
TOKEN_RE = re.compile(r"[0-9a-ząćęłńóśźż]+")

# Synthetic corpus for --demo. One fact per chunk so a wrong retrieval is visible.
SYNTHETIC_CHUNKS = [
    ("agrocamping-faq.md",
     "Telefon i WhatsApp (Maciej): +48 662 398 126. Drugi numer przy pytaniu "
     "o godziny przyjazdu: +48 662 266 730. E-mail: agrocampingolsztyn@gmail.com."),
    ("agrocamping-faq.md",
     "Adres campingu: Młodzieżowa 1, 11-041 Olsztyn, nad jeziorem Ukiel. "
     "Współrzędne: 53.787031, 20.401745."),
    ("agrocamping-faq.md",
     "Jezioro Ukiel na miejscu: kąpiel, pomosty, plaże miejskie w zasięgu spaceru."),
    ("agrocamping-faq.md",
     "Cennik bazowy za noc: osoba dorosła od 13 lat 25 zł, dziecko 3-12 lat 15 zł, "
     "dziecko 0-2 lata bezpłatnie. Mały namiot 20 zł."),
    ("agrocamping-faq.md",
     "Sezon wysoki trwa 1.07-30.09. Dopłata w sezonie wysokim wynosi +23 % do "
     "stawek bazowych."),
    ("agrocamping-faq.md",
     "Formy płatności: BLIK, przelew bankowy, gotówka na miejscu. Zaliczki nie "
     "pobieramy. Anulowanie bezpłatne."),
    ("agrocamping-faq.md",
     "Kamper 50 zł za noc. Przyczepa kempingowa 45 zł. Prąd 230 V: 30 zł za 1 podłączenie."),
    ("operating-model.md",
     "Lead orkiestrator to Claude Code na Opus 5, effort max, plan mode domyślnie. "
     "Lead sam nie pisze kodu produktu."),
    ("operating-model.md",
     "Dev Tier 1 to OMX lead na gpt-5.6-sol. Reasoning max, gdy pracuje sam; "
     "ultra, gdy ma workerów."),
    ("operating-model.md",
     "Planner flot: gdy flota ma powyżej 4 agentów, plan układa Fable 5 max. "
     "Mniejsze floty planuje Opus 5."),
    ("operating-model.md",
     "Kanał Recepcja-AgroCamping: tylko przyjazdy gości i nowe rezerwacje. Agent "
     "nie wysyła tam nic o kodzie, infrastrukturze ani audytach."),
    ("operating-model.md",
     "Twarde zakazy: git add -A, emoji, trailery Co-Authored-By w commitach."),
    ("language-standard.md",
     "Commit message ma wzór type(scope): imperative summary. Typy: feat, fix, "
     "docs, ci, refactor, test, chore."),
    ("language-standard.md",
     "Standard Fleet English z 2026-08-18 uchylony decyzją ownera 2026-11-12."),
    ("language-standard.md",
     "Braki: DO USTALENIA język tytułu i opisu merge requesta."),
    ("agrocamping-stack-narzedziowy.md",
     "Panel recepcji backend: Node.js, Express, TypeScript, Zod, Prisma i SQLite."),
    ("agrocamping-stack-narzedziowy.md",
     "Ollama działa lokalnie i służy tylko do roboczego tłumaczenia. Wynik modelu "
     "wymaga kontroli człowieka."),
    ("agrocamping-stack-narzedziowy.md",
     "Kanoniczny workspace: /home/ms/projects-agrocamping."),
    ("agrocamping-stack-narzedziowy.md",
     "Strona publiczna agrocamping.eu: Next.js + API, Viperhost/DirectAdmin. "
     "Treść publiczna PL/EN/DE."),
    ("agrocamping-stack-narzedziowy.md",
     "Synchronizacja poczty czyta IMAP bez oznaczania wiadomości jako przeczytane."),
    ("agrocamping-stack-narzedziowy.md",
     "Graphify jest indeksem pomocniczym. Nie zastępuje kodu, migracji, testów ani runtime."),
]


def load_questions(path=QUESTIONS_PATH):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


SUFFIXES = ("ami", "ach", "ów", "em", "ie", "ę", "ą", "i", "y", "a", "e", "u")


def tokens(text):
    # ponytail: crude suffix stripping, enough for Polish inflection in a demo
    # corpus; swap for a real stemmer if scores are used to judge a real retriever.
    out = []
    for token in TOKEN_RE.findall(text.lower()):
        for suffix in SUFFIXES:
            if len(token) > len(suffix) + 3 and token.endswith(suffix):
                token = token[:-len(suffix)]
                break
        out.append(token)
    return out


def build_index(chunks):
    """Return search(query, k) -> [(source, text)] using local TF-IDF + cosine."""
    docs = [tokens(text) for _, text in chunks]
    df = Counter()
    for doc in docs:
        df.update(set(doc))
    n = len(docs) or 1
    idf = {term: math.log((1 + n) / (1 + count)) + 1 for term, count in df.items()}

    def vector(terms):
        counts = Counter(terms)
        total = len(terms) or 1
        return {t: (c / total) * idf.get(t, 0.0) for t, c in counts.items()}

    vectors = [vector(doc) for doc in docs]

    def cosine(a, b):
        if not a or not b:
            return 0.0
        dot = sum(value * b.get(term, 0.0) for term, value in a.items())
        norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(
            sum(v * v for v in b.values()))
        return dot / norm if norm else 0.0

    def search(query, k=TOP_K):
        query_vector = vector(tokens(query))
        ranked = sorted(zip(chunks, vectors),
                        key=lambda pair: cosine(query_vector, pair[1]),
                        reverse=True)
        return [(source, text) for (source, text), _ in ranked[:k]]

    return search


SOURCE_DIRS = (
    Path("/home/ms/.local/share/silverbullet/space/projects"),
    Path("/home/ms/.local/share/silverbullet/space"),
)
# The 4 source documents of questions.jsonl; ingestion stays deterministic and
# small (85 .md files in space/projects would bury the expected chunk in noise).
SOURCE_FILES = (
    "agrocamping-faq.md",
    "agrocamping-stack-narzedziowy.md",
    "operating-model.md",
    "language-standard.md",
)


def _find_source(name):
    for directory in SOURCE_DIRS:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        "Brak pliku zrodlowego %s w katalogach: %s"
        % (name, ", ".join(str(d) for d in SOURCE_DIRS)))


def make_rag_search():
    """Index the 4 source docs with the real rag classes; returns search(query, k)."""
    try:
        from rag.chunk import chunks as split_chunks
        from rag.embed import TfIdf
        from rag.store import Store
    except ImportError as exc:
        sys.exit(
            "Brak modułu rag (%s).\n"
            "Uruchom: python3 -I eval/score.py --demo\n"
            "Tryb --demo nie potrzebuje modułu rag." % exc)

    pairs = []
    for name in SOURCE_FILES:
        path = _find_source(name)
        pairs.extend((name, piece)
                     for piece in split_chunks(path.read_text(encoding="utf-8")))
    if not pairs:
        raise RuntimeError("Pliki zrodlowe nie maja tresci.")

    tfidf = TfIdf().fit(text for _, text in pairs)
    # sqlite3 ":memory:" keeps the eval from writing a database next to the repo.
    store = Store(":memory:")
    store.add(pairs, (tfidf.transform(text) for _, text in pairs))

    def search(query, k=TOP_K):
        hits = store.search(tfidf.transform(query), k=k)
        return [(doc_id, text) for _, text, doc_id in hits][:k]

    search.store = store
    return search


def check(question, results):
    expected = question["expected_source"]
    keywords = [k.lower() for k in question["expected_keywords"]]
    blob = "\n".join(text for _, text in results).lower()
    # Compare the bare file name: "projects/agrocamping-faq.md" matches
    # "agrocamping-faq.md", while "not-faq.md" does not.
    sources = [Path(source).name for source, _ in results]
    return (expected in sources,
            any(keyword in blob for keyword in keywords))


def display(question, hit_source, hit_keyword):
    text = question["question"]
    return [str(question["id"]), text, "tak" if hit_source else "nie",
            "tak" if hit_keyword else "nie", "1" if hit_source and hit_keyword else "0"]


def main():
    parser = argparse.ArgumentParser(
        description="Ocena wyszukiwania RAG na pytaniach z eval/questions.jsonl")
    parser.add_argument("--demo", action="store_true",
                        help="dane syntetyczne; nie importuje modułu rag")
    args = parser.parse_args()

    questions = load_questions()
    if args.demo:
        search = build_index(SYNTHETIC_CHUNKS)
        mode = "demo (dane syntetyczne, bez modułu rag)"
    else:
        try:
            search = make_rag_search()
        except RuntimeError as exc:
            sys.exit(
                "Nie udało się podłączyć RAG: %s\n\n"
                "Warunki:\n"
                "  - moduł rag leży w %s (katalog z plikiem rag/ albo rag.py)\n"
                "  - rag.embed eksportuje TfIdf\n"
                "  - obiekt TfIdf ma metodę search(query, k)\n"
                "  - wynik ma pola source i text\n"
                "Kontrakt i warianty: eval/README.md sekcja 6.\n"
                "Bez modułu rag: python3 -I eval/score.py --demo" % (exc, HERE.parent))
        mode = "RAG (rag.store + rag.embed.TfIdf)"

    print("Tryb: %s" % mode)
    print("Pytania: %s   top-%d   próg: plik i słowo kluczowe" % (
        QUESTIONS_PATH, TOP_K))
    print()

    header = ["id", "pytanie", "plik", "slowo", "wynik"]
    rows = [header]
    passed = 0
    source_hits = 0
    keyword_hits = 0
    for question in questions:
        results = search(question["question"], TOP_K)
        hit_source, hit_keyword = check(question, results)
        rows.append(display(question, hit_source, hit_keyword))
        source_hits += hit_source
        keyword_hits += hit_keyword
        passed += hit_source and hit_keyword

    widths = [2, 58, 5, 6, 5]
    for row in rows:
        cells = []
        for cell, width in zip(row, widths):
            if len(cell) > width:
                cell = cell[:width - 1] + "…"
            cells.append(cell.ljust(width))
        print("  ".join(cells))

    total = len(questions)
    print()
    print("Trafny plik: %d / %d" % (source_hits, total))
    print("Trafne słowo: %d / %d" % (keyword_hits, total))
    print("Trafne (oba warunki): %d / %d = %d%%" % (
        passed, total, round(100 * passed / total) if total else 0))
    if args.demo:
        print()
        print("Uwaga: tryb --demo mierzy poprawność skryptu, nie jakość RAG.")


if __name__ == "__main__":
    main()
