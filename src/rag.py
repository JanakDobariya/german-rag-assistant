"""Phase 4: answer questions from the regulations, with citations.

Run from the project root:
    python -m src.rag ask "Wie lange ist die Bearbeitungszeit der Masterarbeit?"
    python -m src.rag ask "How often can I retake an exam?" --degree master
    python -m src.rag demo

Pipeline: question -> (degree filter) -> top-k chunks -> numbered context ->
LLM answers ONLY from the context and cites [1], [2] ... -> answer + sources.
"""
import argparse
import re

from src.llm import chat
from src.vector_store import search

TOP_K = 5

# Short, readable labels for citations.
DOC_LABELS = {
    "APO_Master_Lesefassung_2025.pdf": "APO Master (2025)",
    "FPO_MSc_Informatik_2020.pdf": "FPO M.Sc. Informatik (2020)",
    "APO_Bachelor.pdf": "APO Bachelor",
}
DEGREE_FILES = {
    "master": ["APO_Master_Lesefassung_2025.pdf", "FPO_MSc_Informatik_2020.pdf"],
    "bachelor": ["APO_Bachelor.pdf"],
}

NOT_FOUND = {
    "de": "Dazu finde ich in den vorliegenden Prüfungsordnungen keine Antwort.",
    "en": "I can't find an answer to that in the available exam regulations.",
}

# Lessons from the evaluation with a 3B model:
# - quoted example answers get copied word for word, so there are none here;
# - a final line about citation format made it reply with only "[1]", so the
#   prompt now ENDS with a cue to write sentences, and short replies are retried.
SYSTEM_PROMPT = """You are the Trier Study Assistant. You answer questions about the exam
regulations (Prüfungsordnungen) of Universität Trier, using only the numbered passages
the user gives you.

Rules:
1. Use only facts from the passages. Never use outside knowledge.
2. Write 2-4 complete sentences in {language}, even if the passages are in German.
3. Your first sentence answers the exact question directly: give the number, the time
   limit or yes/no, copied exactly from the passage. Then add the important conditions.
4. Put the passage number in square brackets after each fact, like [1]. Valid numbers
   are 1 to {n_passages}. Never cite § or page numbers in brackets.
5. If no passage answers the question, reply only with: {not_found}
"""

RETRY_NUDGE = {
    "de": "Deine Antwort enthielt keinen Text. Beantworte die Frage in ganzen deutschen Sätzen mit Quellenangabe wie [1].",
    "en": "Your reply contained no text. Answer the question in full English sentences with citations like [1].",
}


# ---------- Questions about the assistant itself (no retrieval needed) ----------

META_PATTERNS = {
    "about": r"\b(who are you|what are you|your name|wer bist du|wie hei(ß|ss)t du|dein name|"
             r"which model|what model|welches modell|welche ki|stell dich vor|introduce yourself)\b",
    "capabilities": r"\b(what can you|what do you know|what (questions|answers) can|how can you help|"
                    r"was kannst du|was wei(ß|ss)t du|wobei kannst du|welche fragen|help me with|^help$|^hilfe$)",
    "greeting": r"^(hi|hey|hello|hallo|moin|servus|guten (morgen|tag|abend)|good (morning|afternoon|evening))\b",
    "thanks": r"^(thanks|thank you|danke|vielen dank|super|great|perfekt)\b",
}

ABOUT_TEXT = {
    "en": (
        "I'm the **Trier Study Assistant**, a portfolio project that answers questions about "
        "the exam regulations of Universität Trier. I run locally on this computer: the answers "
        "are written by **{model}** (via {provider}), and I find the relevant rules with a "
        "multilingual search model (multilingual-e5).\n\n"
    ),
    "de": (
        "Ich bin der **Trier Study Assistant**, ein Portfolio-Projekt, das Fragen zu den "
        "Prüfungsordnungen der Universität Trier beantwortet. Ich laufe lokal auf diesem Rechner: "
        "Die Antworten schreibt **{model}** (über {provider}), die passenden Regeln finde ich mit "
        "einem mehrsprachigen Suchmodell (multilingual-e5).\n\n"
    ),
}

CAPABILITIES_TEXT = {
    "en": (
        "**I can answer questions from these documents:**\n"
        "- General exam regulations for Master's programmes (APO Master, 2025)\n"
        "- Exam regulations for the M.Sc. Informatik (FPO, 2020)\n"
        "- General exam regulations for Bachelor's programmes (APO Bachelor)\n\n"
        "**For example:** thesis time limits, how often you can retake an exam, registration "
        "and deregistration deadlines, illness and medical certificates, recognition of credits "
        "from other universities, how grades are calculated, oral exam length.\n\n"
        "Every answer cites the document, § and page. I can't answer questions outside these "
        "regulations (e.g. cafeteria, fees, housing, visas), and I may make mistakes, so "
        "please check the cited passage."
    ),
    "de": (
        "**Ich beantworte Fragen aus diesen Dokumenten:**\n"
        "- Allgemeine Prüfungsordnung für Masterstudiengänge (APO Master, 2025)\n"
        "- Fachprüfungsordnung M.Sc. Informatik (FPO, 2020)\n"
        "- Allgemeine Prüfungsordnung für Bachelorstudiengänge (APO Bachelor)\n\n"
        "**Zum Beispiel:** Bearbeitungszeit der Abschlussarbeit, wie oft man Prüfungen "
        "wiederholen darf, An- und Abmeldefristen, Krankheit und Attest, Anerkennung von "
        "Leistungen, Notenberechnung, Dauer mündlicher Prüfungen.\n\n"
        "Jede Antwort nennt Dokument, § und Seite. Fragen außerhalb dieser Ordnungen (z. B. "
        "Mensa, Gebühren, Wohnen, Visum) kann ich nicht beantworten, und ich kann mich irren. "
        "Bitte prüfe daher die zitierte Stelle."
    ),
}

GREETING_TEXT = {
    "en": "Hi! Ask me anything about the exam regulations, e.g. *How long is the master thesis?*\n\n",
    "de": "Hallo! Frag mich etwas zu den Prüfungsordnungen, z. B. *Wie lange dauert die Masterarbeit?*\n\n",
}

THANKS_TEXT = {
    "en": "You're welcome! Ask me anything else about the exam regulations.",
    "de": "Gern! Frag mich gern noch etwas zu den Prüfungsordnungen.",
}


def detect_meta(question: str) -> str | None:
    """Return the kind of small-talk question, or None for a real regulation question."""
    q = question.strip().lower()
    if re.search(META_PATTERNS["about"], q):
        return "about"
    if re.search(META_PATTERNS["capabilities"], q):
        return "capabilities"
    if len(q.split()) <= 4:  # only short messages count as a greeting or thanks
        if re.search(META_PATTERNS["greeting"], q):
            return "greeting"
        if re.search(META_PATTERNS["thanks"], q):
            return "thanks"
    return None


def meta_reply(kind: str, language: str) -> str:
    from src.config import LLM_PROVIDER, get_llm_settings

    try:
        model = get_llm_settings()["model"]
    except ValueError:
        model = "a language model"
    about = ABOUT_TEXT[language].format(model=model, provider=LLM_PROVIDER)
    if kind == "about":
        return about + CAPABILITIES_TEXT[language]
    if kind == "capabilities":
        return CAPABILITIES_TEXT[language]
    if kind == "greeting":
        return GREETING_TEXT[language] + CAPABILITIES_TEXT[language]
    return THANKS_TEXT[language]


def detect_language(question: str) -> str:
    """Tiny heuristic: German if it has umlauts/ß or common German words."""
    german_markers = r"[äöüß]|\b(wie|was|wann|wo|wer|darf|kann|kannst|ich|du|der|die|das|ist|eine?|hallo|danke)\b"
    return "de" if re.search(german_markers, question.lower()) else "en"


def detect_degree(question: str) -> str | None:
    q = question.lower()
    if "bachelor" in q:
        return "bachelor"
    if "master" in q:
        return "master"
    return None


def doc_label(hit: dict) -> str:
    label = DOC_LABELS.get(hit["file_name"], hit["file_name"])
    section = f", {hit['sections']}" if hit.get("sections") else ""
    return f"{label}{section}, p. {hit['page']}"


def build_context(hits: list[dict]) -> str:
    return "\n\n".join(f"[{i}] ({doc_label(hit)})\n{hit['text']}" for i, hit in enumerate(hits, start=1))


def build_messages(question: str, hits: list[dict], language: str) -> list[dict]:
    language_name = "German" if language == "de" else "English"
    system = SYSTEM_PROMPT.format(
        not_found=NOT_FOUND[language], language=language_name, n_passages=len(hits)
    )
    user = (
        f"Passages:\n{build_context(hits)}\n\n"
        f"Question: {question}\n\n"
        f"Answer in {language_name}, in complete sentences, with citations:"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def has_text(reply: str) -> bool:
    """True if the reply has real words besides citation brackets."""
    words = re.sub(r"\[\d+\]", " ", reply).split()
    return len(words) >= 3


def is_refusal(reply: str, language: str) -> bool:
    start = reply.lstrip("[ ").lower()
    return any(start.startswith(text[:25].lower()) for text in NOT_FOUND.values())


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})


def retrieve(question: str, degree: str | None, k: int = TOP_K) -> list[dict]:
    if degree is None:
        return search(question, k)
    # Over-fetch, then keep only the documents of the chosen degree.
    allowed = set(DEGREE_FILES[degree])
    return [hit for hit in search(question, k * 4) if hit["file_name"] in allowed][:k]


def answer(question: str, degree: str | None = None, k: int = TOP_K) -> dict:
    language = detect_language(question)
    kind = detect_meta(question)
    if kind:
        return {
            "question": question, "degree": None, "answer": meta_reply(kind, language),
            "refused": False, "uncited": False, "sources": [], "retrieved": [],
            "language": language, "retried": False, "meta": True,
        }

    degree = degree or detect_degree(question)
    hits = retrieve(question, degree, k)
    messages = build_messages(question, hits, language)
    reply = chat(messages).strip()
    retried = False
    if not has_text(reply) and not is_refusal(reply, language):
        # Small models sometimes answer with only "[1]": ask once more, explicitly.
        retried = True
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": RETRY_NUDGE[language]}]
        reply = chat(messages, temperature=0.2).strip()

    refused = is_refusal(reply, language)
    if refused:
        reply = NOT_FOUND[language]  # drop stray brackets/citations around a refusal
    valid = [] if refused else [n for n in cited_numbers(reply) if 1 <= n <= len(hits)]
    return {
        "question": question,
        "degree": degree,
        "answer": reply,
        "refused": refused,
        "uncited": not refused and not valid,  # warning sign for hallucination
        "sources": [
            {"n": n, "label": doc_label(hits[n - 1]), "text": hits[n - 1]["text"], "score": hits[n - 1].get("score")}
            for n in valid
        ],
        "retrieved": [doc_label(h) for h in hits],
        "language": language,
        "retried": retried,
        "meta": False,
    }


def print_result(result: dict) -> None:
    print("\n" + "#" * 80)
    degree = f"  [degree: {result['degree']}]" if result["degree"] else ""
    print(f"QUESTION: {result['question']}{degree}")
    print("#" * 80)
    print(result["answer"])
    if result["sources"]:
        print("\nSources:")
        for source in result["sources"]:
            print(f"  [{source['n']}] {source['label']}")
    if result["uncited"]:
        print("\n⚠ The answer cites no passage - treat it with caution.")


DEMO_QUESTIONS = [
    ("Wie lange ist die Bearbeitungszeit der Masterarbeit?", None),
    ("Wie oft darf ich eine Prüfung im Master wiederholen?", None),
    ("How is the overall grade calculated in the Master?", None),
    ("Can credits from another university be recognized?", "master"),
    ("Wie viel kostet ein Essen in der Mensa?", None),  # not in the documents -> must refuse
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask the Trier Study Assistant.")
    sub = parser.add_subparsers(dest="command", required=True)
    ask_parser = sub.add_parser("ask", help="answer one question")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--degree", choices=["master", "bachelor"], default=None)
    sub.add_parser("demo", help="run preset questions, including one it must refuse")
    args = parser.parse_args()

    if args.command == "ask":
        print_result(answer(args.question, args.degree))
    else:
        for question, degree in DEMO_QUESTIONS:
            print_result(answer(question, degree))
