# RAG AgroCamping

## Co to jest

Ten katalog zawiera rdzeń systemu wyszukiwania dokumentów (RAG) dla projektu AgroCamping. System dzieli dokumenty Markdown na fragmenty. Dla każdego fragmentu system liczy wektor TF-IDF. Wektor pozwala znaleźć fragment, który pasuje do pytania.

System działa lokalnie. System nie potrzebuje sieci ani modelu ML.

## Wymagania

- Python 3.14 (`/usr/bin/python3`).
- numpy 2.5.4.
- Katalog z prawem zapisu na bazę i katalog z dokumentami `.md`.

Instalacja pakietów z PyPI nie jest potrzebna.

## Uruchomienie

Wykonaj kroki w tej kolejności. Uruchamiaj komendy z katalogu `/home/ms/lab/rag-agrocamping`.

1. Utwórz katalog z dokumentami i skopiuj 2 dokumenty:

   ```
   mkdir -p /tmp/rag-docs
   cp /home/ms/.local/share/silverbullet/space/projects/agrocamping-faq.md \
      /home/ms/.local/share/silverbullet/space/projects/agrocamping-kalkulator.md \
      /tmp/rag-docs/
   ```

2. Zaindeksuj dokumenty do bazy SQLite:

   ```
   cd /home/ms/lab/rag-agrocamping
   /usr/bin/python3 -I rag/ingest.py /tmp/rag-docs /tmp/rag.db
   ```

   Wynik: wiersz `ingested N chunks from 2 files into /tmp/rag.db`.

3. Uruchom serwer API:

   ```
   /usr/bin/python3 -I rag/api.py /tmp/rag.db
   ```

   Wynik: wiersz `listening on http://127.0.0.1:8766`. Serwer działa w tym terminalu.

4. W drugim terminalu zadaj pytanie:

   ```
   curl -s -X POST http://127.0.0.1:8766/ask \
     -H 'Content-Type: application/json' \
     -d '{"question": "ile kosztuje domek"}'
   ```

   Wynik: JSON z polami `answer_parts` (lista fragmentów dokumentów) i `sources` (lista par `doc_id` i `score`).

5. Sprawdź stan serwera:

   ```
   curl -s http://127.0.0.1:8766/health
   ```

   Wynik: `{"status": "ok"}`.

Uwaga o formie uruchomienia: flaga `-I` usuwa bieżący katalog z `sys.path`. Dlatego forma `python3 -I -m rag.ingest` NIE działa w tym środowisku i kończy się błędem `No module named 'rag'`. Działają 2 formy:

- `python3 -I rag/ingest.py ...` (zalecana, sprawdzona),
- `python3 -m rag.ingest ...` (bez `-I`).

Pliki `rag/ingest.py` i `rag/api.py` same dodają katalog nadrzędny do `sys.path`, więc obie formy znajdują moduły `rag.*`.

Ponowne uruchomienie kroku 2 zastępuje fragmenty dokumentu o tym samym `doc_id`. Duplikaty nie powstają.

## Test

Sprawdzian używa czystego `assert`. Sprawdzian nie wymaga pytest.

```
cd /home/ms/lab/rag-agrocamping
/usr/bin/python3 -I tests/test_rag.py
```

Wynik: `OK: chunking, L2 norm, SQLite round trip, search`. Kod wyjścia 0.

Sprawdzian weryfikuje 4 rzeczy: podział na fragmenty z zakładką, normę L2 wektora równą 1, zapis i odczyt z SQLite, trafność wyszukiwania dla znanego zapytania.

## Ograniczenia

Ta wersja działa lokalnie bez sieci. Poniższa lista opisuje różnice względem pełnego systemu produkcyjnego.

- Brak biblioteki sentence-transformers. System używa TF-IDF z numpy zamiast embeddingów neuronowych. System dopasowuje słowa, a nie znaczenie. Pytanie z synonimem bez wspólnego słowa może dać niską wartość `score`.
- Brak PostgreSQL z rozszerzeniem pgvector. System używa SQLite. Wyszukiwanie czyta każdy wektor do pamięci i liczy iloczyn skalarny. Przy 100 000 fragmentów ten sposób jest wolny.
- Brak Azure. System nie ma usługi chmurowej, autoryzacji i obsługi wielu użytkowników.
- Brak generowania odpowiedzi przez model językowy. Pole `answer_parts` zawiera fragmenty dokumentów, a nie zdanie odpowiedzi.
- Serwer API używa 1 wątku (`HTTPServer`). Jedno zapytanie obsługuje się w danej chwili.
- Zakładka 80 znaków działa na granicy znaków, a nie zdań. Fragment może zaczynać się w środku wyrazu.
- Pytanie ze słowem, którego nie ma w dokumentach, zwraca pustą listę `answer_parts`. To zachowanie TF-IDF, a nie błąd: system nie zna synonimów. Przykład: pytanie „ile kosztuje domek” daje pusty wynik, gdy dokumenty mówią „cennik” i „stawki”, a nie „domek” i „kosztuje”.
