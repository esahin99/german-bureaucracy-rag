import json
import subprocess
import sys
from pathlib import Path

from bureaucracy_rag.evaluation import answerable, first_relevant_rank, is_relevant, summarize
from bureaucracy_rag.types import Chunk, RetrievedChunk

ROOT = Path(__file__).resolve().parents[1]
Q = {"expected_sources": ["a.html"], "evidence": ["14 days"], "lang": "en"}


def test_relevance_needs_source_and_evidence():
    assert is_relevant(Chunk("1", "Register within 14\n days.", "a.html", "A"), Q)
    assert not is_relevant(Chunk("2", "Register within 14 days.", "b.html", "B"), Q)
    assert not is_relevant(Chunk("3", "Register soon.", "a.html", "A"), Q)


def test_curly_quotes_match_straight_quotes():
    q = {"expected_sources": ["a"], "evidence": ["two years' work"]}
    assert is_relevant(Chunk("1", "two years’ work experience", "a", "A"), q)


def test_rank_and_summary():
    hits = [RetrievedChunk(Chunk(str(i), t, "a.html", "A"), 0) for i, t in
            enumerate(["nothing", "within 14 days"], 1)]
    assert first_relevant_rank(hits, Q) == 2
    m = summarize([1, 2, None, 5], ["en", "en", "tr", "tr"])
    assert m["hit@1"] == 0.25 and m["hit@3"] == 0.5 and m["hit@6"] == 0.75
    assert m["hit@3_en"] == 1.0 and m["hit@3_tr"] == 0.0
    assert answerable(Q, [hits[1].chunk]) and not answerable(Q, [hits[0].chunk])


def test_questions_file_is_valid():
    rows = [json.loads(x) for x in (ROOT / "eval/questions.jsonl").read_text().splitlines() if x]
    assert len({r["id"] for r in rows}) == len(rows)
    assert all(r["lang"] in {"en", "tr"} and r["expected_sources"] and r["evidence"] for r in rows)


def test_experiments_script_runs_end_to_end(corpus, tmp_path):
    raw, _ = corpus
    questions = tmp_path / "q.jsonl"
    questions.write_text(json.dumps({"id": "x", "lang": "en", "question": "days to register",
        "expected_sources": ["anmeldung.html"], "evidence": ["14 days"]}) + "\n")
    readme = tmp_path / "README.md"
    readme.write_text("top\n<!-- results:start -->\nold\n<!-- results:end -->\nbottom\n")
    subprocess.run(
        [sys.executable, str(ROOT / "eval/experiments.py"), "--embedder", "hashing", "--quick",
         "--raw-dir", str(raw), "--questions", str(questions), "--out", str(tmp_path / "out"),
         "--readme", str(readme)],
        check=True, capture_output=True, cwd=tmp_path,
    )
    text = readme.read_text()
    assert "old" not in text and "| Setup |" in text and text.endswith("bottom\n")
    assert (tmp_path / "out" / "experiments.json").exists()
