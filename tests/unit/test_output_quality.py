import pytest

from vqa_explanation.demo.service import LiveService, ReplayService
from vqa_explanation.inference.output_quality import output_warning, script_issues


@pytest.mark.parametrize("text", [
    "Đáp án: ghế\nGiải thích: ghế dài màu xanh.",
    "Tiếng Việt và số 42", "COCO, café, Wi-Fi, USB, 12:30", "😀 1 + 2 = 3",
])
def test_latin_names_vietnamese_and_symbols_do_not_trigger_script_warning(text):
    assert script_issues(text) == {"non_latin_scripts": [], "replacement_character": False}
    assert output_warning(text, "base") == "base"


@pytest.mark.parametrize(("text", "scripts"), [
    ("ghếベン", ["KATAKANA"]), ("Bàn凳", ["CJK"]), ("ghế а", ["CYRILLIC"]),
    ("あ한字", ["CJK", "HANGUL", "HIRAGANA"]),
    ("\U00020000", ["CJK"]),
])
def test_script_warning_keeps_original_characters(text, scripts):
    assert script_issues(text)["non_latin_scripts"] == scripts
    assert "ngoài hệ Latin" in output_warning(text, "base")


def test_replacement_character_has_its_own_warning():
    assert script_issues("ghế\ufffd") == {
        "non_latin_scripts": [], "replacement_character": True}
    assert "ký tự thay thế" in output_warning("ghế\ufffd", "base")


def test_live_reports_script_issue_without_repairing_model_output():
    import io

    from PIL import Image

    raw = "Đáp án: ghếベン\nGiải thích: nó có chỗ ngồi dài."
    runner = type("Runner", (), {"generate": lambda *_args, **_kwargs: raw})()
    service = LiveService(runner, {"experiment_id": "M1_SFT"})
    image = io.BytesIO()
    Image.new("RGB", (16, 16), "green").save(image, format="PNG")
    result = service.predict(image.getvalue(), "Đây là gì?")
    assert result.raw_output == raw and result.answer == "ghếベン"
    assert result.format_valid and "ngoài hệ Latin" in result.warning
    assert not service.lock.locked()


def test_replay_keeps_saved_output_and_latency():
    row = {"prediction_answer": "Bàn凳", "prediction_explanation": "màu xanh",
           "raw_output": "Đáp án: Bàn凳\nGiải thích: màu xanh", "format_valid": True,
           "latency_seconds": 3.14, "question": "Vật gì?"}
    service = ReplayService.__new__(ReplayService)
    service.by_id = {"q1": row}
    result = service.example("q1")
    assert result["raw_output"] == row["raw_output"]
    assert result["latency_seconds"] == 3.14 and result["answer"] == "Bàn凳"
    assert "ngoài hệ Latin" in result["warning"]


def test_latin_decoding_preserves_vietnamese_eos_and_symbols():
    from vqa_explanation.inference.output_quality import latin_token_suppression

    class Tokenizer:
        all_special_ids = [0]

        def batch_decode(self, ids, **kwargs):
            tokens = ["<eos>", "ghế", "ベン", "凳", "\ufffd", "\n", "xanh", "", "é", "π", "😀"]
            return [tokens[index[0]] for index in ids]

    assert latin_token_suppression(Tokenizer(), 11) == [2, 3, 4, 7, 9]
    with pytest.raises(ValueError, match="positive"):
        latin_token_suppression(Tokenizer(), 0)
    with pytest.raises(ValueError, match="complete"):
        broken = Tokenizer()
        broken.batch_decode = lambda *args, **kwargs: []
        latin_token_suppression(broken, 3)


@pytest.mark.parametrize("text", ["ghế\u30d9\u30f3", "Bàn\u51f3", "ảnh\ufffd", "\u03c0"])
def test_answer_display_marks_script_errors_without_changing_input(text):
    from vqa_explanation.inference.output_quality import display_output_text

    original = text
    assert "lỗi ký tự" in display_output_text(text, "Rỗng")
    assert text == original


def test_answer_display_preserves_vietnamese_and_empty_state():
    from vqa_explanation.inference.output_quality import display_output_text

    text = "Ghế xanh, Tiếng Việt, COCO, Wi-Fi, USB và 42 😀"
    assert display_output_text(text, "Rỗng") == text
    assert display_output_text(None, "Rỗng") == "Rỗng"


def test_comparison_display_keeps_raw_script_error_in_details():
    from copy import deepcopy

    from app.space.interface import render_results

    item = {"status": "ok", "model": "m1", "label": "M1", "answer": "ghế\u30d9\u30f3",
            "explanation": "màu xanh", "raw_output": "Đáp án: ghế\u30d9\u30f3", "warning": "",
            "latency_seconds": 1.0}
    before = deepcopy(item)
    markup = render_results([item])
    visible, detail = markup.split("<details>", 1)
    assert "\u30d9" not in visible and "lỗi ký tự" in visible
    assert item["raw_output"] in detail and item == before
