import src.rag as rag

HITS = [
    {"file_name": "APO_Master_Lesefassung_2025.pdf", "page": 14, "sections": "§ 15", "text": "Die Bearbeitungszeit beträgt sechs Monate."},
    {"file_name": "APO_Bachelor.pdf", "page": 10, "sections": "", "text": "Bachelor text."},
]


def test_detect_language():
    assert rag.detect_language("Wie oft darf ich eine Prüfung wiederholen?") == "de"
    assert rag.detect_language("How often can I retake an exam?") == "en"


def test_detect_degree():
    assert rag.detect_degree("Masterarbeit Frist") == "master"
    assert rag.detect_degree("Bachelor thesis") == "bachelor"
    assert rag.detect_degree("Wie wird die Note gebildet?") is None


def test_context_is_numbered_with_labels():
    context = rag.build_context(HITS)
    assert context.startswith("[1] (APO Master (2025), § 15, p. 14)")
    assert "[2] (APO Bachelor, p. 10)" in context


def test_cited_numbers():
    assert rag.cited_numbers("Sechs Monate [1]. Siehe auch [2][1].") == [1, 2]


def test_answer_keeps_only_valid_citations(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda q, k: HITS)
    monkeypatch.setattr(rag, "chat", lambda messages, temperature=0.0: "Sechs Monate [1] und [7].")
    result = rag.answer("Wie lange dauert die Masterarbeit?")
    assert [s["n"] for s in result["sources"]] == [1]
    assert result["degree"] == "master"
    assert not result["uncited"]


def test_degree_filter(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda q, k: HITS)
    hits = rag.retrieve("x", "bachelor")
    assert [h["file_name"] for h in hits] == ["APO_Bachelor.pdf"]


def test_refusal_is_detected(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda q, k: HITS)
    monkeypatch.setattr(rag, "chat", lambda messages, temperature=0.0: rag.NOT_FOUND["de"])
    result = rag.answer("Wie viel kostet die Mensa?")
    assert result["refused"] and not result["uncited"]


def test_prompt_has_no_copyable_example_answers():
    system = rag.build_messages("Wie oft?", HITS, "de")[0]["content"]
    assert "zweimal" not in system and "Betreuerin" not in system
    assert "1 to 2" in system  # valid citation range


def test_prompt_ends_with_a_cue_to_write_sentences():
    user = rag.build_messages("Wie oft?", HITS, "de")[1]["content"]
    assert user.rstrip().endswith("with citations:")


def test_citation_only_reply_is_retried(monkeypatch):
    replies = iter(["[1]", "Sechs Monate. [1]"])
    monkeypatch.setattr(rag, "search", lambda q, k: HITS)
    monkeypatch.setattr(rag, "chat", lambda messages, temperature=0.0: next(replies))
    result = rag.answer("Wie lange dauert die Masterarbeit?")
    assert result["retried"] and result["answer"] == "Sechs Monate. [1]"


def test_bracketed_refusal_is_recognised(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda q, k: HITS)
    monkeypatch.setattr(rag, "chat", lambda messages, temperature=0.0: "[" + rag.NOT_FOUND["de"] + "] [1] [2]")
    result = rag.answer("Was kostet die Mensa?")
    assert result["refused"] and result["sources"] == [] and result["answer"] == rag.NOT_FOUND["de"]


def test_meta_questions_are_detected():
    assert rag.detect_meta("okay so can you tell me ur name and all which model u are and what answers u can give me") == "about"
    assert rag.detect_meta("Wer bist du?") == "about"
    assert rag.detect_meta("Was kannst du?") == "capabilities"
    assert rag.detect_meta("hallo") == "greeting"
    assert rag.detect_meta("thanks!") == "thanks"


def test_real_questions_are_not_meta():
    for question in [
        "Wie lange ist die Bearbeitungszeit der Masterarbeit?",
        "Can I write my master thesis in English?",
        "Hallo, wie oft darf ich eine Prüfung im Master wiederholen?",
        "How is the overall grade calculated in the Master?",
    ]:
        assert rag.detect_meta(question) is None, question


def test_meta_question_skips_search_and_llm(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("should not be called")
    monkeypatch.setattr(rag, "search", fail)
    monkeypatch.setattr(rag, "chat", fail)
    result = rag.answer("Wer bist du und welches Modell bist du?")
    assert result["meta"] and not result["refused"] and not result["uncited"]
    assert "Trier Study Assistant" in result["answer"] and "Prüfungsordnung" in result["answer"]
