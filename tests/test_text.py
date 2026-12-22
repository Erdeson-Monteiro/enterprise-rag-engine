import itertools

import pytest

from app.text import chunk_text, normalize_text, split_sentences, tokenize


def test_normalization_ignores_accents_and_case() -> None:
    assert normalize_text("Segurança É Essencial!") == "seguranca e essencial!"
    assert tokenize("Política de Férias — Ação") == ["politica", "de", "ferias", "acao"]


def test_sentences_are_split_at_punctuation_and_line_breaks() -> None:
    assert split_sentences("Uma. Duas!\nTrês") == ["Uma.", "Duas!", "Três"]


def test_short_text_is_a_single_chunk_and_blank_text_has_none() -> None:
    assert chunk_text("  Texto curto.  ") == ["Texto curto."]
    assert chunk_text("   ") == []


def test_chunks_respect_the_limit_and_repeat_the_end_of_the_previous_one() -> None:
    text = " ".join(f"Sentença número {i} sobre políticas de acesso." for i in range(12))

    chunks = chunk_text(text, chunk_size=120, chunk_overlap=30)

    assert len(chunks) > 3
    assert all(len(chunk) <= 120 for chunk in chunks)
    for previous, current in itertools.pairwise(chunks):
        assert any(previous.endswith(current[:size]) for size in range(10, 31))


@pytest.mark.parametrize("overlap", [0, 10, 25])
def test_no_word_is_lost_or_cut_when_a_sentence_does_not_fit_in_a_chunk(overlap: int) -> None:
    words = [f"palavra{i}" for i in range(100)]

    chunks = chunk_text(" ".join(words), chunk_size=50, chunk_overlap=overlap)

    assert all(len(chunk) <= 50 for chunk in chunks)
    assert {word for chunk in chunks for word in chunk.split()} == set(words)


def test_text_without_spaces_is_still_split() -> None:
    chunks = chunk_text("x" * 1000, chunk_size=100, chunk_overlap=0)

    assert all(len(chunk) <= 100 for chunk in chunks)
    assert "".join(chunks).count("x") >= 1000
