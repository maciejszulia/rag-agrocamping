# Zestaw ewaluacyjny RAG AgroCamping

Legenda: „MUSI” to wymóg. „NIE WOLNO” to zakaz. „POWINIEN” to zalecenie. „MOŻE” to zezwolenie. „Lub” znaczy co najmniej 1 człon wyliczenia. „Albo” znaczy dokładnie 1 człon wyliczenia.

## 1. Cel

Zestaw mierzy 1 rzecz: czy wyszukiwanie RAG zwraca właściwy dokument dla pytania o fakt z dokumentacji AgroCamping.

Zestaw NIE mierzy jakości odpowiedzi modelu językowego. Zestaw mierzy wyłącznie etap wyszukiwania.

## 2. Pliki

| Plik | Zawartość |
|---|---|
| `questions.jsonl` | 20 pytań. 1 pytanie na 1 linię. |
| `score.py` | Skrypt oceny. |
| `README.md` | Ten opis. |

Pola 1 linii pliku `questions.jsonl`:

| Pole | Znaczenie |
|---|---|
| `id` | Numer pytania od 1 do 20. |
| `question` | Pytanie po polsku. |
| `expected_source` | Nazwa pliku, który zawiera odpowiedź. |
| `expected_keywords` | Od 2 do 4 słów. Co najmniej 1 słowo MUSI wystąpić we fragmencie zwróconym przez RAG. |

Pytania pochodzą z 4 dokumentów:

| Dokument | Ścieżka | Liczba pytań |
|---|---|---|
| `agrocamping-faq.md` | `~/.local/share/silverbullet/space/projects/` | 8 |
| `agrocamping-stack-narzedziowy.md` | `~/.local/share/silverbullet/space/projects/` | 4 |
| `operating-model.md` | `~/.local/share/silverbullet/space/` | 5 |
| `language-standard.md` | `~/.local/share/silverbullet/space/` | 3 |

Dokumenty `operating-model.md` i `language-standard.md` leżą w katalogu `space/`. Katalog `space/projects/` ich nie zawiera.

## 3. Uruchomienie

Ostrzeżenie: sieć do PyPI nie działa. Skrypt używa wyłącznie biblioteki standardowej. Skrypt NIE importuje `numpy`.

Skrypt używa składni dostępnej w Pythonie 3.6 lub nowszym. Sprawdzona wersja: 3.14.10. [DO USTALENIA: minimalna wersja Pythona sprawdzona testem]

Tryb demo nie potrzebuje modułu `rag`. Uruchom z katalogu repozytorium:

```
/usr/bin/python3 -I eval/score.py --demo
```

Tryb rzeczywisty używa modułu `rag`:

```
/usr/bin/python3 -I eval/score.py
```

Skrypt działa z dowolnego katalogu. Ścieżki są liczone względem pliku `score.py`.

### 3.1. Flaga `-I`

Flaga `-I` uruchamia Pythona w trybie izolowanym. Tryb izolowany usuwa katalog skryptu z listy `sys.path`. Skrypt `score.py` dodaje ten katalog sam.

Skutek: `score.py` importuje moduł `rag` z katalogu `eval/../rag`. Sprawdź to poleceniem `ls eval/../rag`.

## 4. Co mierzy 1 pytanie

Skrypt wykonuje dla 1 pytania 3 kroki:

1. Wywołuje wyszukiwanie. Skrypt pobiera `top-3` fragmenty.
2. Sprawdza warunek 1: czy nazwa pliku `expected_source` występuje wśród źródeł tych 3 fragmentów. Skrypt porównuje końcówkę nazwy, więc `projects/agrocamping-faq.md` pasuje do `agrocamping-faq.md`.
3. Sprawdza warunek 2: czy co najmniej 1 słowo z `expected_keywords` występuje w treści tych 3 fragmentów. Skrypt porównuje bez uwzględnienia wielkości liter.

Pytanie jest trafne wtedy, gdy oba warunki są spełnione.

Skrypt liczy osobno 3 wartości:

| Wartość | Znaczenie |
|---|---|
| Trafny plik | Liczba pytań, dla których warunek 1 jest spełniony. |
| Trafne słowo | Liczba pytań, dla których warunek 2 jest spełniony. |
| Trafne (oba warunki) | Liczba pytań, dla których oba warunki są spełnione. Ta wartość jest wynikiem końcowym. |

## 5. Jak czytać wynik

Skrypt wypisuje tabelę z 5 kolumnami:

| Kolumna | Znaczenie |
|---|---|
| `id` | Numer pytania. |
| `pytanie` | Treść pytania. Skrypt skraca treść do 57 znaków. |
| `plik` | `tak`, gdy warunek 1 jest spełniony. |
| `slowo` | `tak`, gdy warunek 2 jest spełniony. |
| `wynik` | `1`, gdy oba warunki są spełnione. W przeciwnym razie `0`. |

Ostatnia linia ma postać `Trafne (oba warunki): N / 20 = P%`.

Wartości odniesienia dla trybu demo: 20 z 20, czyli 100 %. Wynik mniejszy niż 20 oznacza błąd w skrypcie, nie błąd w RAG.

Wartość odniesienia dla trybu rzeczywistego: brak. Pierwszy przebieg na prawdziwym indeksie ustala punkt odniesienia.

Wynik 100 % w trybie demo NIE dowodzi jakości RAG. Tryb demo używa 21 ręcznie napisanych fragmentów. Te fragmenty są łatwiejsze od prawdziwej bazy.

## 6. Jak działa tryb rzeczywisty

Tryb rzeczywisty używa klas z modułu `rag`, czyli tego samego kodu, który obsługuje produkcję.

Skrypt wykonuje 3 kroki:

1. Skrypt czyta 4 dokumenty źródłowe z tabeli w sekcji 2.
2. Skrypt dzieli każdy dokument na fragmenty funkcją `rag.chunk.chunks`. Funkcja używa okna 400 znaków z zakładką 80 znaków.
3. Skrypt liczy wektory TF-IDF klasą `rag.embed.TfIdf`. Skrypt zapisuje fragmenty w bazie `rag.store.Store` w pamięci, nie na dysku.

Skrypt wybiera ten katalog plików źródłowych świadomie. Katalog `space/projects/` zawiera 85 plików `.md`. Indeks wszystkich plików zwiększa szum i zaniża trafność dla pytań z tego zestawu.

Skrypt nie zapisuje pliku bazy danych. Parametr `:memory:` zostawia bazę w pamięci procesu.

### 6.1. Wymagania trybu rzeczywistego

Warunki poprawnego przebiegu:

1. Moduł `rag` MUSI leżeć w katalogu `eval/../rag`.
2. Moduł `rag` MUSI eksportować `chunk.chunks`, `embed.TfIdf` i `store.Store`.
3. Każdy z 4 plików źródłowych MUSI leżeć w jednym z 2 katalogów: `space/projects/` lub `space/`.
4. Klasa `rag.embed.TfIdf` MUSI mieć metody `fit` i `transform`.
5. Klasa `rag.store.Store` MUSI mieć metody `add` i `search`.
6. Metoda `Store.search` MUSI zwracać krotki `(score, text, doc_id)`.

Skrypt NIE dopasowuje innych nazw metod. Skrypt nie zawiera warstwy zgodności. Kontrakt jest 1.

Jeżeli import modułu `rag` się nie powiedzie, skrypt wypisuje polecenie trybu demo. Skrypt kończy pracę z kodem wyjścia 1.

## 7. Zmiana zestawu pytań

Warunki dodania pytania:

1. Odpowiedź MUSI być w dokładnie 1 dokumencie z tabeli w sekcji 2.
2. Pytanie MUSI dotyczyć faktu, nie wiedzy ogólnej.
3. `expected_keywords` MUSI zawierać od 2 do 4 słów.
4. Każde słowo z `expected_keywords` MUSI wystąpić w dokumencie dosłownie.

Warunek 4 jest ważny. Wyszukiwanie porównuje słowa bez odmiany. Słowo w mianowniku nie pasuje do tego samego słowa w bierniku.

Sprawdź każde słowo poleceniem `grep -c -F "<słowo>" <plik>`. Wynik większy niż 0 znaczy, że słowo występuje w pliku.

## 8. Czego zestaw nie mierzy

Zestaw NIE mierzy:

- jakości generowanej odpowiedzi;
- wierności odpowiedzi względem źródła;
- odporności na pytania spoza dokumentacji;
- opóźnienia wyszukiwania;
- jakości rankingu poza pozycją `top-3`.

Zestaw mierzy wyłącznie to, czy wyszukiwanie trafia w dokument i czy zwrócony fragment zawiera oczekiwane słowo.
