from copy import deepcopy

import pytest

from vqa_explanation.demo import conversation as chats
from vqa_explanation.demo.service import DemoError


def payload(model="m1", status="ok", question="Ảnh gì?"):
    return {"question": question, "image_sha256": "original", "results": [{
        "model": model, "status": status, "answer": "<ảnh>",
        "explanation": "Giải thích nguyên văn.", "warning": "",
        "raw_output": "<script>raw & unchanged</script>", "latency_seconds": 0.25,
        "error": "Không tạo được kết quả",
    }]}


def conversation(session=None, question="Ảnh gì?", image="image.png", model="m1"):
    staged = chats.prepare_turn(session or chats.empty_session(), image, question, model,
                                attached=True)
    return chats.complete_turn(staged, payload(model, question=question), model)


def test_staging_does_not_commit_an_unfinished_turn():
    original = chats.empty_session()
    staged = chats.prepare_turn(original, "image.png", "Ảnh gì?", "m1", attached=True)
    assert original == chats.empty_session()
    assert chats.active_chat(staged)["turns"] == 0
    assert len(chats.display_messages(staged, pending=True)) == 3
    assert chats.active_chat(staged)["messages"][-1]["content"] == "Ảnh gì?"


def test_followup_reuses_image_and_preserves_every_raw_result():
    first = conversation()
    assert chats.request_image({"text": "Có ai?"}, first) == "image.png"
    staged = chats.prepare_turn(first, "image.png", "Có ai?", "m4", attached=False)
    final = chats.complete_turn(staged, payload("m4", question="Có ai?"), "m4")
    chat = chats.active_chat(final)
    assert chat["turns"] == 2
    assert len(chat["messages"]) == 5
    assert chat["payloads"] == [payload(), payload("m4", question="Có ai?")]
    assert chats.active_chat(first)["turns"] == 1
    assert chat["messages"][-1]["content"].endswith("M4 — 0.25 giây")
    assert "&lt;ảnh&gt;" in chat["messages"][-1]["content"]


def test_replacing_image_adds_it_to_the_correct_turn():
    initial = conversation()
    staged = chats.prepare_turn(initial, "other.png", "Có ai?", "m1", attached=True)
    assert chats.active_chat(staged)["messages"][-2]["content"] == {"path": "other.png"}
    assert chats.active_chat(initial)["image"] == "image.png"


@pytest.mark.parametrize("result", [payload("m2"), payload(status="error"), {"results": []}])
def test_bad_result_never_becomes_an_assistant_answer(result):
    staged = chats.prepare_turn(chats.empty_session(), "x.png", "Ảnh gì?", "m1", attached=True)
    before = deepcopy(staged)
    with pytest.raises(DemoError):
        chats.complete_turn(staged, result, "m1")
    assert staged == before


def test_new_and_restore_keep_histories_and_images_separate():
    initial = conversation()
    identity = initial["active"]
    blank = chats.new_conversation(initial)
    assert chats.active_chat(blank) is None
    assert chats.request_image({}, blank) is None
    second = conversation(blank, "Ảnh thứ hai?", "second.jpg", "m4")
    restored = chats.select_conversation(second, identity)
    assert chats.active_chat(restored)["image"] == "image.png"
    assert chats.active_chat(restored)["model"] == "m1"
    assert len(chats.history_choices(restored)) == 2
    assert chats.active_chat(second)["image"] == "second.jpg"


def test_limits_bound_session_memory_without_truncating_existing_turns():
    state = chats.empty_session()
    for index in range(chats.MAX_CHATS + 2):
        state = conversation(chats.new_conversation(state), f"Ảnh {index}?")
    assert len(state["chats"]) == chats.MAX_CHATS
    for _ in range(chats.MAX_TURNS - 1):
        state = conversation(state)
    before = deepcopy(state)
    with pytest.raises(DemoError, match="20 lượt"):
        chats.prepare_turn(state, "image.png", "Tiếp?", "m1", attached=False)
    assert state == before


def test_unknown_history_and_multiple_images_are_rejected():
    with pytest.raises(DemoError):
        chats.select_conversation(chats.empty_session(), "unknown")
    with pytest.raises(DemoError, match="một ảnh"):
        chats.request_image({"files": ["a.png", "b.png"]}, chats.empty_session())


def test_failure_keeps_original_payload_and_history_without_committing_a_reply():
    first = conversation()
    failed = chats.record_failure(first, {"error": "GPU lỗi", "payload": payload(status="error")})
    assert chats.active_chat(failed)["messages"] == chats.active_chat(first)["messages"]
    assert chats.details(failed)["last_failure"]["payload"] == payload(status="error")
    assert chats.details(first)["last_failure"] is None
    assert chats.details(failed)["answers"][-1]["error"] == "GPU lỗi"


def test_navigation_and_newer_requests_invalidate_late_replies():
    state = chats.ConversationSession(conversation())
    ticket, original = state.begin()
    state.change(chats.new_conversation)
    assert not state.commit(ticket, original)
    assert state.snapshot()["active"] is None
    old, _ = state.begin()
    new, current = state.begin()
    assert not state.commit(old, original)
    assert state.commit(new, current)
    assert state.current(new)
    clone = deepcopy(state)
    clone.change(lambda data: conversation(data))
    assert clone.snapshot() != state.snapshot()


def test_saved_example_retains_exact_outputs_and_never_supplies_thumbnail_for_inference():
    case = {"question": "Ảnh gì?", "question_id": "1", "image_id": "2",
            "original_image_sha256": "original",
            "outputs": {"m1": payload()["results"][0], "m3": payload("m3")["results"][0]}}
    before = deepcopy(case)
    saved = chats.open_example(chats.empty_session(), {"id": "main"}, case, "thumbnail.webp")
    assert chats.request_image({}, saved) is None
    assert chats.request_image({"files": ["original.png"]}, saved) == "original.png"
    chat = chats.active_chat(saved)
    assert "Kết quả đã lưu" in chat["messages"][-1]["content"]
    assert chat["last_request"]["origin"] == "saved"
    pair = chats.saved_case_payload({"id": "main"}, case, ["m1", "m3"])
    compared = chats.record_comparison(saved, pair, ["m1", "m3"])
    assert compared["chats"][0]["comparison"]["inference_performed"] is False
    for actual, mid in zip(pair["results"], ["m1", "m3"], strict=True):
        assert actual["raw_output"] == case["outputs"][mid]["raw_output"]
    assert case == before
    with pytest.raises(DemoError):
        chats.saved_case_payload({"id": "main"}, case, ["m4"])


@pytest.mark.parametrize("field,value", [("question", "Khác?"), ("image_sha256", "changed")])
def test_comparison_and_reply_reject_a_different_image_or_question(field, value):
    current = conversation()
    wrong = payload()
    wrong[field] = value
    with pytest.raises(DemoError, match="không khớp"):
        chats.record_comparison(current, wrong, ["m1"])
    staged = chats.prepare_turn(current, "image.png", "Ảnh gì?", "m1", attached=False)
    chats.active_chat(staged)["pending"]["image_sha256"] = "original"
    with pytest.raises(DemoError, match="không khớp"):
        chats.complete_turn(staged, wrong, "m1")


def test_comparison_rejects_a_missing_or_different_model():
    for result in [payload('m4'),
                   {'question': 'Ảnh gì?', 'image_sha256': 'original', 'results': []}]:
        with pytest.raises(DemoError, match='mô hình'):
            chats.record_comparison(conversation(), result, ['m1', 'm3'])


def test_saved_example_warns_about_script_anomalies_without_rewriting_output():
    raw = 'Đáp án: ghếベン\nGiải thích: có chỗ để ngồi'
    case = {'question': 'Ngồi ở đâu?', 'question_id': 'q', 'image_id': 'i',
            'original_image_sha256': 'a' * 64,
            'outputs': {'m4': {'answer': 'ghếベン', 'explanation': 'có chỗ để ngồi',
                               'raw_output': raw}}}
    result = chats.saved_case_payload({'id': 'study'}, case, ['m4'])['results'][0]
    assert result['answer'] == 'ghếベン' and result['raw_output'] == raw
    assert 'ngoài hệ Latin' in result['warning']
    assert 'warning' not in case['outputs']['m4']


def test_chat_marks_script_errors_but_preserves_full_payload():
    item = payload()
    item["results"][0].update(answer="ghế\u30d9\u30f3", raw_output="Đáp án: ghế\u30d9\u30f3")
    before = deepcopy(item)
    staged = chats.prepare_turn(chats.empty_session(), "image.png", item["question"], "m1",
                                attached=True)
    final = chats.complete_turn(staged, item, "m1")
    assert "\u30d9" not in chats.active_chat(final)["messages"][-1]["content"]
    assert "lỗi ký tự" in chats.active_chat(final)["messages"][-1]["content"]
    assert chats.details(final)["answers"] == [before] and item == before


def test_draft_image_is_separate_from_committed_answer():
    initial = conversation()
    draft = chats.set_draft_image(initial, "next.png")
    assert initial["draft_image"] is None
    assert chats.active_chat(draft)["image"] == "image.png"
    assert chats.request_image({}, draft) == "next.png"
    staged = chats.prepare_turn(draft, "next.png", "Có ai?", "m1", attached=True)
    final = chats.complete_turn(staged, payload(question="Có ai?"), "m1")
    assert final["draft_image"] is None
    assert chats.active_chat(final)["image"] == "next.png"


def test_failure_retains_draft_and_navigation_clears_it():
    initial = conversation()
    draft = chats.set_draft_image(initial, "next.png")
    failed = chats.record_failure(draft, {"error": "GPU bận"})
    assert failed["draft_image"] == "next.png"
    assert chats.new_conversation(failed)["draft_image"] is None
    assert chats.select_conversation(failed, initial["active"])["draft_image"] is None


def test_export_preserves_raw_results_without_local_paths_or_shared_references():
    import json

    initial = conversation()
    compared = chats.record_comparison(initial, payload(), ["m1"])
    failed = chats.record_failure(compared, {"question": "Có ai?", "error": "GPU bận"})
    before = deepcopy(failed)
    exported = chats.export_case(failed)
    assert exported["comparisons"] == [payload()]
    assert exported["answers"] == chats.details(failed)["answers"]
    assert exported["last_failure"]["error"] == "GPU bận"
    assert "image.png" not in json.dumps(exported)
    assert failed == before
    exported["answers"][0]["results"][0]["raw_output"] = "changed"
    assert chats.export_case(failed)["answers"][0]["results"][0]["raw_output"] == (
        payload()["results"][0]["raw_output"])
    with pytest.raises(DemoError, match="Chưa có kết quả"):
        chats.export_case(chats.empty_session())
