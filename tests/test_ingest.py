from src.ingest import chunk_page, chunk_words, clean_page, find_repeated_lines


def test_chunk_words_overlap():
    words = list(range(10))
    chunks = chunk_words(words, size=4, overlap=1)
    assert chunks[0] == [0, 1, 2, 3]
    assert chunks[1][0] == 3  # overlap of one word
    assert chunks[-1][-1] == 9  # nothing lost at the end


def test_chunk_words_empty():
    assert chunk_words([], size=4, overlap=1) == []


def test_hyphenation_is_joined():
    assert "Prüfungsanspruch" in clean_page("der Prüfungs-\nanspruch", repeated=set())


def test_repeated_headers_are_removed():
    words = ["Prüfung", "Semester", "Modul", "Note", "Frist"]
    pages = [f"VERKÜNDUNGSBLATT Seite {i}\n{words[i]} ist wichtig" for i in range(5)]
    repeated = find_repeated_lines(pages)
    cleaned = clean_page(pages[0], repeated)
    assert "VERKÜNDUNGSBLATT" not in cleaned
    assert "Prüfung ist wichtig" in cleaned


def test_section_is_tracked_across_pages():
    chunks, section = chunk_page("§ 4 Regelstudienzeit\nDie Regelstudienzeit beträgt vier Semester.", "")
    assert chunks[0]["sections"] == ["§ 4"]
    next_chunks, _ = chunk_page("Fortsetzung ohne neue Überschrift.", section)
    assert next_chunks[0]["sections"] == ["§ 4"]


def test_cross_references_are_not_sections():
    text = "§ 13 Schriftliche Prüfungen\nText über Klausuren.\n§ 16 Abs. 2 gilt entsprechend.\nWeiter in § 13."
    chunks, section = chunk_page(text, "")
    assert chunks[0]["sections"] == ["§ 13"]
    assert section == "§ 13"


def test_heading_on_its_own_line():
    chunks, section = chunk_page("§ 15\nMasterarbeit\nDie Masterarbeit ist eine Prüfungsleistung.", "")
    assert section == "§ 15"
