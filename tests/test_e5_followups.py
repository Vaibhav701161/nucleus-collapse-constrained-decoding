from analysis.e5_followups import tokenization_roundtrip


class LeadingSpaceTokenizer:
    def decode(
        self,
        token_ids,
        *,
        skip_special_tokens,
        clean_up_tokenization_spaces,
    ):
        assert skip_special_tokens is False
        assert clean_up_tokenization_spaces is False
        return "{"

    def encode(self, text, *, add_special_tokens):
        assert text == "{"
        assert add_special_tokens is False
        return [426]


def test_token_id_change_is_not_counted_as_a_byte_change():
    result = tokenization_roundtrip(LeadingSpaceTokenizer(), [29912])

    assert result["retokenized_ids_changed"] is True
    assert result["decoded_bytes_changed"] is False
