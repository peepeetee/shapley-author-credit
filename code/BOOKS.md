# Books to download

Every number below was checked on its gutenberg.org page on Nov 1, 2026 (民國115年11月1日). Each page says "Public domain in the USA", and every author died long enough ago to be public domain in Canada too.

For each book, open `https://www.gutenberg.org/ebooks/<number>`, click **Plain Text UTF-8**, and save the file into the folder shown. File names don't matter, but each must end in `.txt`. The folder name becomes the author's name in the results.

## The 12 authors (11 folders; `austen` is split into two pseudo-authors)

| Folder | Books (number) | Plain-text size |
|---|---|---|
| `books/austen/` | Pride and Prejudice (1342), Emma (158), Sense and Sensibility (161), Persuasion (105) | 754 kB, 912 kB, 696 kB, 486 kB |
| `books/dickens/` | Great Expectations (1400), A Tale of Two Cities (98) | 1.0 MB, 788 kB |
| `books/trollope/` | Barchester Towers (3409), The Warden (619) | 1.1 MB, 417 kB |
| `books/eliot/` | Middlemarch (145) | 1.8 MB |
| `books/charlotte/` | Jane Eyre (1260), Villette (9182) | 1.0 MB, 1.1 MB |
| `books/emily/` | Wuthering Heights (768) | 678 kB |
| `books/anne/` | Agnes Grey (767), The Tenant of Wildfell Hall (969) | 399 kB, 972 kB |
| `books/shakespeare/` | The Complete Works (100) | 5.4 MB |
| `books/whitman/` | Leaves of Grass (1322) | 762 kB |
| `books/twain/` | Huckleberry Finn (76), Tom Sawyer (74) | 608 kB, 424 kB |
| `books/doyle/` | The Adventures of Sherlock Holmes (1661), The Hound of the Baskervilles (2852) | 593 kB, 379 kB |

Authors get one to three books each, so pay-by-volume differs from an equal split. Shakespeare is the deliberate outlier for volume.

## Base-model books (`books/base/`, 21 books)

Moby Dick (2701), Frankenstein (84), Dracula (345), The Picture of Dorian Gray (174), The Count of Monte Cristo (1184), War and Peace (2600), The War of the Worlds (36), The Time Machine (35), Treasure Island (120), Jekyll and Hyde (43), Crime and Punishment (2554), Ulysses (4300), Alice's Adventures in Wonderland (11), Gulliver's Travels (829), Walden (205), The Works of Edgar Allan Poe Vol. 2 (2148), The Awakening (160), The Great Gatsby (64317), The Prince (1232), The Iliad, Pope's translation (6130), Leviathan (3207).

None of these authors is one of the 12. Two candidates were dropped: Metamorphosis (5200), whose page says "Copyrighted", and Beowulf (16328), which is a different translation than planned.

## Build the data file

```
python books.py books data.pt --split austen --order austen,dickens,trollope,shakespeare,whitman,twain,doyle
```

The `--order` list puts the proposal's first-stage authors first, so `coalitions.py --authors 8` runs Austen's two halves, Dickens, Trollope, Shakespeare, Whitman, Twain and Doyle. Eliot and the three Brontës join at the 12-author stage. The script prints the final order; check it before the 8-author run.
