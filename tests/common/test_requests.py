from chatterbox_vllm.common.definitions.requests import TTSRequest


def test_ttsrequest_defaults_and_request_id():
    r = TTSRequest(text="hello")
    assert r.text == "hello"
    assert r.voice == "default"
    assert r.reference_audio is None
    assert r.language == "en"
    assert r.exaggeration == 0.5
    assert r.temperature == 0.8
    assert r.top_p == 0.8
    assert r.min_p == 0.1
    assert r.repetition_penalty == 2.0
    assert r.stream is False
    assert isinstance(r.request_id, str) and len(r.request_id) > 0


def test_two_requests_have_distinct_ids():
    assert TTSRequest(text="a").request_id != TTSRequest(text="b").request_id
