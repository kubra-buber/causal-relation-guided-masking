"""Unit tests for DistilRoBERTa-base fast tokenization and word-to-subword alignment."""

from __future__ import annotations

import pytest

from src.dataset import parse_document
from src.tokenization import align_document, load_distilroberta_tokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return load_distilroberta_tokenizer("distilroberta-base", add_prefix_space=True)


def test_tokenizer_fast_and_prefix_space(tokenizer):
    assert tokenizer.is_fast is True
    assert tokenizer.cls_token == "<s>"
    assert tokenizer.sep_token == "</s>"
    assert tokenizer.pad_token == "<pad>"
    assert tokenizer.mask_token == "<mask>"


def test_alignment_multiword_multisubword_repeated_and_overlapping(tokenizer):
    # Includes:
    # - multi-word trigger ("counter-offensive launch")
    # - multi-subword trigger ("anti-imperialist")
    # - repeated trigger word ("attack" twice in same document; only second is annotated)
    # - punctuation & Unicode characters ("naïve", "—")
    # - overlapping triggers (causal span [0, 3] overlaps non-causal span [1, 2])
    raw = {
        "id": "align_edge_001",
        "title": "Alignment Edge Cases",
        "tokens": [
            ["The", "anti-imperialist", "counter-offensive", "launch", "—", "a", "naïve", "attack", "—", "failed", "."],
            ["A", "second", "attack", "succeeded", "."],
        ],
        "sentences": [
            "The anti-imperialist counter-offensive launch — a naïve attack — failed.",
            "A second attack succeeded.",
        ],
        "events": [
            {
                "id": "E_CAUSAL_MULTI",
                "type": "Attack",
                "type_id": 1,
                "mention": [
                    {
                        "id": "M_MULTI",
                        "trigger_word": "anti-imperialist counter-offensive launch",
                        "sent_id": 0,
                        "offset": [1, 4],
                    }
                ],
            },
            {
                "id": "E_NONCAUSAL_OVERLAP",
                "type": "SubEvent",
                "type_id": 2,
                "mention": [
                    {
                        "id": "M_OV",
                        "trigger_word": "counter-offensive",
                        "sent_id": 0,
                        "offset": [2, 3],
                    }
                ],
            },
            {
                "id": "E_REPEATED_SECOND",
                "type": "Attack",
                "type_id": 1,
                "mention": [
                    {
                        "id": "M_REP2",
                        "trigger_word": "attack",
                        "sent_id": 1,
                        "offset": [2, 3],
                    }
                ],
            },
        ],
        "causal_relations": {
            "CAUSE": [["E_CAUSAL_MULTI", "E_REPEATED_SECOND"]],
            "PRECONDITION": [],
        },
    }

    doc = parse_document(raw, split="train")
    td = align_document(doc, tokenizer)
    assert td.alignment_issues == []

    am_by_id = {am.mention.mention_id: am for am in td.aligned_mentions}

    # Multi-word + multi-subword trigger captures ALL constituent subwords
    m_multi = am_by_id["M_MULTI"]
    assert m_multi.num_words == 3
    assert m_multi.num_subwords >= 5
    assert "anti-imperialist" in m_multi.decoded_text
    assert "counter-offensive" in m_multi.decoded_text
    assert "launch" in m_multi.decoded_text

    # Repeated word "attack": M_REP2 must map strictly to sentence 1 word 2 (doc word 13), NOT sent 0 word 7!
    m_rep = am_by_id["M_REP2"]
    first_attack_span = td.word_to_subword_span[7]
    second_attack_span = td.word_to_subword_span[13]
    assert first_attack_span != second_attack_span
    assert m_rep.subword_span == second_attack_span
    assert m_rep.decoded_text == "attack"

    # Overlapping causal + non-causal triggers: causal-precedence rule
    m_ov = am_by_id["M_OV"]
    ov_set = set(range(*m_ov.subword_span))
    multi_set = set(range(*m_multi.subword_span))
    assert ov_set.issubset(multi_set)
    assert td.overlapping_mention_pairs == 1
    assert td.overlap_subwords == ov_set
    assert td.cross_category_overlap_subwords == ov_set
    # Because causal takes precedence, all shared subwords are in causal_event_subwords, NOT other_event_subwords
    assert ov_set.issubset(td.causal_event_subwords)
    assert ov_set.isdisjoint(td.other_event_subwords)
    assert td.other_event_subwords == set()
    assert td.all_event_subwords == td.causal_event_subwords | td.other_event_subwords
