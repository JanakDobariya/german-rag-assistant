from src.evaluate import contains_keyword, first_relevant_rank, is_relevant

ITEM = {"evidence": "bis zu zweimal wiederholt", "files": ["APO_Master"]}
HITS = [
    {"file_name": "APO_Bachelor.pdf", "text": "kann bis zu zweimal wiederholt werden"},  # wrong document
    {"file_name": "APO_Master_Lesefassung_2025.pdf", "text": "Noten und Leistungspunkte"},
    {"file_name": "APO_Master_Lesefassung_2025.pdf", "text": "kann bis zu zweimal wiederholt werden"},
]


def test_relevance_needs_right_document_and_evidence():
    assert not is_relevant(HITS[0], ITEM)
    assert not is_relevant(HITS[1], ITEM)
    assert is_relevant(HITS[2], ITEM)


def test_first_relevant_rank():
    assert first_relevant_rank(HITS, ITEM) == 3
    assert first_relevant_rank(HITS[:2], ITEM) is None


def test_contains_keyword_is_case_insensitive():
    assert contains_keyword("Sie können die Prüfung ZWEIMAL wiederholen.", ["zweimal"])
    assert not contains_keyword("einmal", ["zweimal"])
