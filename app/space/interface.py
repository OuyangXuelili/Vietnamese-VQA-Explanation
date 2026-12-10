"""One interface for research results and new-image comparisons."""

import base64
import hashlib
import html
import json
import logging
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from vqa_explanation.demo.gpu_status import status_payload
from vqa_explanation.demo.multi_model import validate_models
from vqa_explanation.demo.service import MAX_IMAGE_BYTES, DemoError, decode_image, validate_question
from vqa_explanation.inference.output_quality import display_output_text

COMPARISON_URL = "https://ouyangxuelili-vietnamese-vqa-explanation.static.hf.space/standalone.html"


def read_image(image_path):
    if not image_path:
        raise DemoError("Hãy chọn ảnh JPEG hoặc PNG từ máy.")
    try:
        path = Path(image_path)
        if not path.is_file() or not 0 < path.stat().st_size <= MAX_IMAGE_BYTES:
            raise DemoError("Ảnh phải có dữ liệu và không quá 6 MB.")
        with path.open("rb") as stream:
            data = stream.read(MAX_IMAGE_BYTES + 1)
    except OSError as error:
        raise DemoError("Ảnh không còn trong phiên. Hãy tải lại ảnh.") from error
    decode_image(data)
    return data


def read_request(image_path, question, selected):
    question = validate_question(question)
    validate_models(selected)
    return read_image(image_path), question, selected


def render_results(results):
    rows = []
    for result in results:
        label = html.escape(MODEL_LABELS.get(result.get("model"), result["label"]))
        if result["status"] == "error":
            rows.append(
                f'<article class="result-row"><h3>{label}</h3>'
                f'<p class="result-error">{html.escape(result["error"])}</p></article>'
            )
            continue
        answer = html.escape(display_output_text(result["answer"], "(Đáp án rỗng)"))
        explanation = html.escape(
            display_output_text(result["explanation"], "(Không có giải thích)"))
        warning = html.escape(result["warning"])
        raw = html.escape(result["raw_output"])
        seconds = result["latency_seconds"]
        rows.append(
            f'<article class="result-row"><h3>{label}</h3>'
            f'<div><p class="result-label">Đáp án</p><p class="result-answer">{answer}</p></div>'
            '<div><p class="result-label">Lời giải thích</p>'
            f'<p class="result-text">{explanation}</p>'
            f'<p class="result-note">{seconds:.2f} giây</p><p class="result-note">{warning}</p>'
            f"<details><summary>Đầu ra gốc</summary><pre>{raw}</pre></details></div></article>"
        )
    return '<div class="model-results">' + "".join(rows) + "</div>"


def create_interface(predict, registry, *, ready, comparison_data=None, static_dir=None,
                     runtime_state=None):
    import gradio as gr

    from vqa_explanation.demo import conversation as chats

    static = Path(static_dir) if static_dir else Path(__file__).resolve().parents[1] / "static"
    choices = [(MODEL_LABELS[key], key) for key in registry["models"]]
    decoding_note = (
        "Demo giới hạn token ngoài hệ Latin khi sinh; đầu ra gốc và mã cấu hình "
        "được giữ trong chi tiết. Giới hạn này không bảo đảm câu trả lời đúng "
        "hoặc hoàn toàn bằng tiếng Việt. "
        if registry.get("demo_decoding_profile") == "latin_script_v1" else ""
    )
    groups = (comparison_data or {}).get("groups", [])
    example_groups = {group["id"]: group for group in groups}
    examples = []
    for index, group in enumerate(groups[:2]):
        cases = group["cases"][:2] if index == 0 else group["cases"][2:3]
        examples.extend({**case, "group_id": group["id"]}
                        for case in cases)
    thumbnails = [decode_image(base64.b64decode(case["image"].split(",", 1)[1]))
                  for case in examples]
    placeholder = (
        '<div class="chat-welcome"><h2>Hỏi về nội dung trong ảnh</h2>'
        '<p>Chọn ảnh ở khung bên phải, rồi đặt câu hỏi bằng tiếng Việt.</p></div>'
        if ready else
        '<div class="chat-welcome"><h2>Xem câu trả lời đã lưu</h2>'
        '<p>Chọn một ví dụ trong khung ảnh để xem đáp án, giải thích và đối chiếu.</p></div>'
    )
    empty = ('<div class="image-welcome">'
             '<svg viewBox="0 0 48 48" aria-hidden="true"><rect x="6" y="8" width="36" '
             'height="32" rx="4"/><circle cx="17" cy="19" r="3"/>'
             '<path d="m8 36 10-10 8 7 6-6 8 9"/></svg>'
             '<h2>Ảnh để quan sát</h2><p>' + (
                 'Chọn ảnh JPEG hoặc PNG, tối đa 6 MB' if ready else
                 'Chọn một ví dụ bên dưới để xem đáp án và lời giải thích') + '</p></div>')
    with gr.Blocks(title="VQA · Hỏi đáp ảnh tiếng Việt", fill_height=True,
                   fill_width=True, delete_cache=(3600, 3600)) as demo:
        session = gr.State(chats.ConversationSession())
        with gr.Row(elem_id="workspace-header"):
            gr.HTML('<div class="workspace-brand"><strong>VQA</strong>'
                    '<span>Hỏi đáp ảnh tiếng Việt</span></div>', padding=False,
                    elem_id="workspace-brand")
            with gr.Row(elem_id="workspace-nav"):
                show_chat = gr.Button("Hỏi ảnh", elem_id="nav-chat")
                show_results = gr.Button("Kết quả nghiên cứu", elem_id="nav-results")
                show_method = gr.Button("Về dự án", elem_id="nav-project")
            initial_status = (runtime_state or status_payload(
                "live" if ready else "configuration_missing",
                "service_ready" if ready else "backend_not_configured",
                "GPU sẵn sàng để hỏi ảnh mới." if ready
                else "Chưa cấu hình phiên GPU; chỉ xem kết quả đã lưu.",
            ))
            gr.HTML('<span class="connection-status">' + html.escape(
                initial_status.get("message", "Đang kiểm tra GPU.")
            ) + '</span>', padding=False, elem_id="runtime-status")

        with gr.Tabs(selected="chat", elem_id="workspace-views"):
            with gr.Tab("Hỏi ảnh", id="chat", elem_id="chat-view"):
                with gr.Row(elem_id="workspace-body"):
                    with gr.Column(scale=4, min_width=320, elem_id="question-panel"):
                        with gr.Row(elem_id="question-toolbar"):
                            gr.HTML('<h2>' + ('Hỏi về ảnh' if ready else 'Câu trả lời') + '</h2>',
                                    padding=False)
                            new = gr.Button("Phiên mới", elem_id="new-conversation")
                        with gr.Row(elem_id="session-controls"):
                            history = gr.Dropdown([], value=None, label="Phiên gần đây",
                                                  visible=False, filterable=False, container=False,
                                                  elem_id="conversation-history")
                            model = gr.Dropdown(choices, value="m1", label="Mô hình trả lời",
                                                show_label=False, filterable=False,
                                                interactive=ready, container=False,
                                                elem_id="chat-model")
                        with gr.Column(elem_id="chat-feed"):
                            conversation = gr.Chatbot(
                                label="Câu hỏi và lời giải thích", show_label=False,
                                container=False,
                                height=None, min_height=0, scale=0, layout="bubble",
                                buttons=["copy"], feedback_options=None, placeholder=placeholder,
                                autoscroll=False, render_markdown=True, sanitize_html=True,
                                allow_tags=False, allow_file_downloads=False,
                                elem_id="conversation")
                        with gr.Column(elem_id="composer-area", scale=0):
                            error = gr.HTML("", padding=False, elem_id="chat-error")
                            composer = gr.MultimodalTextbox(
                                label="Câu hỏi và ảnh", show_label=False, container=False,
                                file_count="single", file_types=[".jpg", ".jpeg", ".png"],
                                sources=["upload"], lines=1, max_lines=5, max_plain_text_length=500,
                                placeholder="Bạn muốn hỏi gì về ảnh?" if ready else
                                "Chọn ví dụ bên trái để xem kết quả",
                                interactive=ready, visible=ready, submit_btn=True, stop_btn=False,
                                elem_id="chat-composer")
                            gr.Markdown("Enter để gửi · Shift + Enter để xuống dòng" if ready else
                                        "Hỏi ảnh mới cần kết nối GPU", elem_id="image-note")
                        with gr.Row(elem_id="case-actions"):
                            go_compare = gr.Button("So sánh câu trả lời", interactive=False,
                                                   elem_id="open-comparison")
                            save_case = gr.Button("Lưu kết quả", interactive=False,
                                                  elem_id="save-case")
                        export_links = gr.File(file_count="multiple", interactive=False,
                                               show_label=False, container=False,
                                               elem_id="export-links")
                        with gr.Accordion("Thông tin phiên và đầu ra gốc", open=False,
                                          visible=False,
                                          elem_id="reply-details") as details:
                            payload = gr.JSON(label="Hồ sơ các lượt trả lời và lỗi")
                    with gr.Column(scale=6, min_width=280, elem_id="image-panel"):
                        with gr.Row(elem_id="image-toolbar"):
                            gr.HTML('<h2>Không gian ảnh</h2>', padding=False)
                            upload = gr.UploadButton("Chọn ảnh",
                                                     file_types=[".jpg", ".jpeg", ".png"],
                                                     file_count="single", type="filepath",
                                                     interactive=ready, elem_id="choose-image")
                        with gr.Tabs(selected="picture", elem_id="image-modes"):
                            with gr.Tab("Ảnh đang xem", id="picture", elem_id="picture-view"):
                                image_empty = gr.HTML(empty, padding=False, elem_id="image-empty")
                                with gr.Column(visible=False,
                                               elem_id="active-image") as active_image:
                                    preview = gr.Image(show_label=False, interactive=False,
                                                       buttons=["fullscreen"], container=False,
                                                       type="filepath", elem_id="image-preview")
                                    context = gr.Markdown("", elem_id="image-context")
                                with gr.Column(visible=bool(examples),
                                               elem_id="quick-examples") as quick:
                                    gr.Markdown("Thử một ví dụ đã có kết quả",
                                                elem_id="examples-heading")
                                    gallery = gr.Gallery(
                                        [(image, case["question"])
                                         for image, case in zip(thumbnails, examples, strict=True)],
                                        columns=3, rows=1, height=148, show_label=False,
                                        container=False, interactive=False, allow_preview=False,
                                        buttons=[], object_fit="cover", elem_id="example-gallery")
                            with gr.Tab("So sánh câu trả lời", id="comparison",
                                        elem_id="image-comparison-view"):
                                gr.Markdown("## Đối chiếu trên cùng ảnh\n"
                                            "Chọn ví dụ hoặc gửi câu hỏi, "
                                            "sau đó chọn các mô hình cần so sánh.",
                                            elem_id="comparison-intro")
                                with gr.Accordion("Mô hình đối chiếu", open=True, visible=False,
                                                  elem_id="inline-comparison") as comparison_panel:
                                    comparison_note = gr.Markdown("")
                                    compare_models = gr.CheckboxGroup(choices, value=["m1", "m3"],
                                                               label="Mô hình cần đối chiếu")
                                    compare = gr.Button("So sánh trên cùng ảnh", variant="primary")
                                    compared = gr.HTML("", elem_id="comparison-result")
            with gr.Tab("Kết quả", id="results", elem_id="saved-view"):
                back_results = gr.Button("Trở lại hỏi ảnh", elem_classes="back-to-chat")
                if comparison_data:
                    body, data, script = comparison_markup(comparison_data, static)
                    gr.HTML(html_template=body, comparison_data=data, apply_default_css=False,
                            padding=False, js_on_load=script +
                            "\nmountComparison(element, props.comparison_data);")
                else:
                    gr.Markdown(f"[Mở kết quả nghiên cứu]({COMPARISON_URL}).")
            with gr.Tab("Về dự án", id="project", elem_id="project-view"):
                back_method = gr.Button("Trở lại hỏi ảnh", elem_classes="back-to-chat")
                gr.Markdown(
                    "# Hỏi đáp ảnh có lời giải thích\n\n"
                    "Mỗi lượt nhận một ảnh và một câu hỏi tiếng Việt. Mô hình trả về đáp án "
                    "và lời giải thích. Lịch sử giúp xem lại; mô hình chưa dùng các lượt trước "
                    "làm ngữ cảnh.\n\n"
                    "## Các mô hình\n"
                    "- M0: Qwen2.5-VL-3B-Instruct gốc.\n"
                    "- M1: học có giám sát trên train, checkpoint 3683.\n"
                    "- M2: học tiếp từ M1 trên câu trả lời được ưu tiên.\n"
                    "- M3: DPO với mô hình tham chiếu M1 cố định.\n"
                    "- M4: DPO thêm thành phần giữ đáp án; thử nghiệm thăm dò.\n\n"
                    "## Đối chiếu đúng phạm vi\n"
                    "Ví dụ đã lưu dùng mẫu cố định 30 ảnh validation. Mục kết quả có bảng "
                    "của toàn bộ 1.407 câu hỏi; tách nghiên cứu chính và M4. Không dùng "
                    "vài ảnh demo để kết luận chất lượng. EM và Token F1 đo đáp án; "
                    "ROUGE-L và BERTScore đo tương đồng giải thích, chưa xác nhận giải thích "
                    "đúng theo ảnh. Nhãn người đánh giá độc lập còn thiếu.\n\n"
                    "## Vận hành\n"
                    "Ảnh mới cần GPU. Suy luận FP32/NF4 tách khỏi benchmark FP16 đã lưu. "
                    f"{decoding_note}"
                    "Lịch sử chỉ lưu trong phiên: tối đa tám hội thoại, mỗi cuộc 20 lượt. "
                    "Ảnh tạm có thể hết hạn; khi đó cần tải lại. Không tải ảnh riêng tư.\n\n"
                    "Nguồn: [ViVQA-X](https://github.com/duongtruongbinh/ViVQA-X), "
                    "[COCO](https://cocodataset.org/) và "
                    "[Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct).",
                    elem_classes="method-content",
                )

        cached_images = [row["image"]["path"] for row in (gallery.value or [])]
        demo.load(fn=None, js=CHAT_SETUP, queue=False, api_name=False, show_progress="hidden")
        show_chat.click(fn=None, js=navigation_script("chat"), queue=False,
                        api_name=False, show_progress="hidden")
        show_results.click(fn=None, js=navigation_script("results"), queue=False,
                           api_name=False, show_progress="hidden")
        show_method.click(fn=None, js=navigation_script("project"), queue=False,
                          api_name=False, show_progress="hidden")
        for button in (back_results, back_method):
            button.click(fn=None, js=navigation_script("chat"), queue=False,
                         api_name=False, show_progress="hidden")

        outputs = [conversation, composer, history, model, error, payload, details, quick,
                   preview, context, active_image, comparison_panel, compare_models,
                   comparison_note, compared, compare, image_empty, upload,
                   save_case, export_links, go_compare]

        def view(data, *, draft=None, message="", busy=False, retain_draft=False):
            chat = chats.active_chat(data)
            saved = bool(chat and chat.get("origin") == "saved"
                         and not data.get("draft_image"))
            available = list(examples[chat["example_index"]]["outputs"]) if saved else list(
                registry["models"])
            draft_image = data.get("draft_image")
            image_path = draft_image or (chat["image"] if chat else None)
            selected = chat["model"] if chat else "m1"
            pair = (chat.get("comparison_models") if chat else None) or list(
                dict.fromkeys([selected, "m3" if selected != "m3" else "m1"]))
            pair = [mid for mid in pair if mid in available]
            note = ("Kết quả đã lưu · " + ", ".join(mid.upper() for mid in available)
                    + "; không chạy mô hình.") if saved else (
                "Giữ nguyên ảnh và câu hỏi. Các mô hình chạy lần lượt trên GPU.")
            comparison = chat.get("comparison") if chat else None
            records = chats.details(data)
            latest_error = data.get("failure")
            if latest_error:
                message = message or latest_error["error"]
            rendered = render_results(comparison["results"]) if comparison else ""
            if latest_error and latest_error.get("operation") == "comparison":
                rendered = ""
            caption = ("Ảnh mới đã chọn · Gửi câu hỏi để nhận kết quả" if draft_image else
                       "Ví dụ đã lưu — câu " + str(chat["example"]["question_id"])
                       + " · Tải ảnh từ máy nếu muốn hỏi câu mới" if saved
                       else "Ảnh đang dùng · Có thể đặt thêm câu hỏi" if chat else "")
            return (
                chats.display_messages(data),
                gr.update(interactive=ready and not busy,
                          placeholder=("Tải ảnh từ máy để đặt câu hỏi mới" if saved else
                                       "Bạn muốn hỏi gì về ảnh?"),
                          **({} if retain_draft else {"value": draft})),
                gr.update(choices=chats.history_choices(data), value=data["active"],
                          interactive=True, visible=bool(data["chats"])),
                gr.update(choices=[(MODEL_LABELS[mid], mid) for mid in available],
                          value=selected, interactive=not busy and (ready or saved)),
                f'<p role="alert">{html.escape(message)}</p>' if message else "",
                records, gr.update(visible=bool(chat or latest_error)),
                gr.update(visible=not image_path and bool(examples)),
                gr.update(value=image_path), caption,
                gr.update(visible=bool(image_path)),
                gr.update(visible=bool(chat and chat.get("last_request")
                                       and not draft_image), open=True),
                gr.update(choices=[(MODEL_LABELS[mid], mid) for mid in available], value=pair,
                          interactive=not busy),
                note, rendered,
                gr.update(interactive=bool(chat and not draft_image and not busy)),
                gr.update(visible=not image_path),
                gr.update(interactive=ready and not busy),
                gr.update(interactive=bool(chat and not draft_image and not busy)),
                gr.update(value=None, visible=False),
                gr.update(interactive=bool(chat and not draft_image and not busy)),
            )

        def update_draft(message, state):
            files = (message or {}).get("files") or []
            path = str(files[0]) if files else None
            if path == state.snapshot().get("draft_image"):
                updates = [gr.skip() for _ in outputs]
                updates[4] = ""
                return tuple(updates)
            try:
                if path:
                    read_image(path)
                return view(state.change(lambda data: chats.set_draft_image(data, path)),
                            retain_draft=True)
            except DemoError as problem:
                updates = [gr.skip() for _ in outputs]
                updates[4] = '<p role="alert">' + html.escape(str(problem)) + '</p>'
                return tuple(updates)

        def attach_image(path, message, state):
            try:
                read_image(path)
            except DemoError as problem:
                raise gr.Error(str(problem)) from problem
            draft = {"text": (message or {}).get("text", ""), "files": [str(path)]}
            data = state.change(lambda data: chats.set_draft_image(data, str(path)))
            return view(data, draft=draft)

        upload.upload(attach_image, inputs=[upload, composer, session], outputs=outputs,
                      queue=False, api_name=False, show_progress="hidden").then(
            fn=None, js=SHOW_PICTURE, queue=False, api_name=False)
        go_compare.click(fn=None, js=SCROLL_COMPARISON, queue=False,
                         api_name=False, show_progress="hidden")
        def save_active(state):
            with TemporaryDirectory(prefix="vqa_export_") as folder:
                paths = []
                for filename, body in export_documents(state.snapshot()).items():
                    path = Path(folder) / filename
                    path.write_text(body, encoding="utf-8")
                    paths.append(str(path))
                yield gr.update(value=paths, visible=True)

        save_case.click(save_active,
                        inputs=session, outputs=export_links, queue=False,
                        api_name=False, show_progress="hidden")

        def clear(state):
            return view(state.change(chats.new_conversation))

        new.click(clear, inputs=session, outputs=outputs, queue=False,
                  api_name=False, show_progress="hidden").then(
            fn=None, js=navigation_script("chat"), queue=False,
            api_name=False, show_progress="hidden")
        conversation.clear(clear, inputs=session, outputs=outputs, queue=False,
                           api_name=False, show_progress="hidden")

        def restore(identity, state):
            if identity == state.snapshot()["active"]:
                return tuple(gr.skip() for _ in outputs)
            return view(state.change(lambda data: chats.select_conversation(data, identity)))

        history.input(restore, inputs=[history, session], outputs=outputs,
                      queue=False, api_name=False, show_progress="hidden").then(
            fn=None, js=navigation_script("chat"), queue=False,
            api_name=False, show_progress="hidden")

        def choose_example(index, state):
            index = int(index)
            if not 0 <= index < len(examples):
                raise gr.Error("Ví dụ không có trong bộ kết quả.")
            def opened(data):
                case = examples[index]
                data = chats.open_example(
                    data, example_groups[case["group_id"]], case, cached_images[index])
                chats.active_chat(data)["example_index"] = index
                return data
            return view(state.change(opened))

        def choose_gallery(state, evt: gr.SelectData):
            return choose_example(evt.index, state)

        gallery.select(choose_gallery, inputs=session, outputs=outputs,
                       queue=False, api_name=False, show_progress="hidden")

        def saved_model(selected, state):
            data = state.snapshot()
            chat = chats.active_chat(data)
            if (not chat or chat.get("origin") != "saved" or data.get("draft_image")
                    or selected == chat["model"]):
                return [gr.skip()] * len(outputs)
            case = examples[chat["example_index"]]
            item = chats.saved_case_payload(example_groups[case["group_id"]], case, [selected])
            def changed(current):
                target = chats.active_chat(current)
                target["model"] = selected
                target["messages"][-1]["content"] = chats.result_text(
                    item["results"][0], saved=True)
                target["payload"] = item
                target["payloads"] = (target["payloads"] + [item])[-chats.MAX_TURNS * 2:]
                return current
            return view(state.change(changed))

        model.input(saved_model, inputs=[model, session], outputs=outputs,
                    queue=False, api_name=False, show_progress="hidden")

        def send(message, selected, state):
            ticket, before = state.begin()
            message = message or {"text": "", "files": []}
            result = None
            request = {"question": message.get("text", ""), "models": [selected]}
            try:
                if not ready:
                    raise DemoError("Hỏi ảnh mới cần GPU. Hãy chọn ví dụ để xem kết quả đã lưu.")
                path = chats.request_image(message, before)
                data, question, _ = read_request(path, message.get("text", ""), [selected])
                request.update(question=question, image_sha256=hashlib.sha256(data).hexdigest())
                staged = chats.prepare_turn(before, path, question, selected,
                                            attached=bool(message.get("files")))
                chats.active_chat(staged)["pending"]["image_sha256"] = request["image_sha256"]
                # Render the attached image once; streaming it twice can stall Gradio's client.
                pending = [gr.skip() for _ in outputs]
                pending[1] = gr.update(interactive=False)
                pending[3] = gr.update(interactive=False)
                for index in (17, 18, 20):
                    pending[index] = gr.update(interactive=False)
                pending[19] = gr.update(visible=False)
                pending[4] = '<p role="status">Đang xem ảnh…</p>'
                yield tuple(pending)
                _, result = predict(path, question, [selected])
                final = chats.complete_turn(staged, result, selected)
                if state.commit(ticket, final) and state.current(ticket):
                    yield view(final)
                else:
                    yield tuple(gr.skip() for _ in outputs)
            except Exception as problem:
                if not isinstance(problem, (DemoError, gr.Error)):
                    logging.getLogger(__name__).exception("Image question failed")
                text = (str(problem) if isinstance(problem, (DemoError, gr.Error)) else
                        "Chưa tạo được câu trả lời. Hãy thử gửi lại.")
                record = {**request, "operation": "answer", "status": "error", "error": text,
                          "payload": result}
                failed = chats.record_failure(before, record)
                if state.commit(ticket, failed) and state.current(ticket):
                    yield view(failed, draft=message, message=text)
                else:
                    yield tuple(gr.skip() for _ in outputs)

        composer.submit(send, inputs=[composer, model, session], outputs=outputs,
                        concurrency_limit=None, trigger_mode="once", api_name="chat",
                        show_progress="hidden")
        composer.input(update_draft, inputs=[composer, session], outputs=outputs,
                       queue=False, api_name=False, show_progress="hidden")

        def compare_current(selected, state):
            ticket, before = state.begin()
            chat = chats.active_chat(before)
            result = None
            request = {"operation": "comparison", "models": selected}
            try:
                validate_models(selected)
                if len(selected) < 2:
                    raise DemoError("Chọn ít nhất hai mô hình để đối chiếu.")
                if before.get("draft_image"):
                    raise DemoError("Gửi câu hỏi với ảnh mới trước khi so sánh.")
                if not chat or not chat.get("last_request"):
                    raise DemoError("Chọn ví dụ hoặc gửi câu hỏi trước khi đối chiếu.")
                context = chat["last_request"]
                chat["comparison_models"] = list(selected)
                request.update(question=context["question"], image_sha256=context["image_sha256"])
                yield view(before, busy=True, retain_draft=True)
                if context["origin"] == "saved":
                    case = examples[chat["example_index"]]
                    result = chats.saved_case_payload(
                        example_groups[case["group_id"]], case, selected)
                else:
                    if not ready:
                        raise DemoError("Đối chiếu ảnh mới cần GPU.")
                    original = read_image(context["image"])
                    if hashlib.sha256(original).hexdigest() != context["image_sha256"]:
                        raise DemoError("Ảnh đã đổi. Hãy gửi lại ảnh và câu hỏi để đối chiếu.")
                    _, result = predict(context["image"], context["question"], selected)
                final = chats.record_comparison(before, result, selected)
                if state.commit(ticket, final) and state.current(ticket):
                    yield view(final, retain_draft=True)
                else:
                    yield tuple(gr.skip() for _ in outputs)
            except Exception as problem:
                if not isinstance(problem, (DemoError, gr.Error)):
                    logging.getLogger(__name__).exception("Image comparison failed")
                text = (str(problem) if isinstance(problem, (DemoError, gr.Error)) else
                        "Chưa đối chiếu được. Hãy thử lại.")
                failed = chats.record_failure(before, {**request, "status": "error", "error": text,
                                                       "payload": result})
                if state.commit(ticket, failed) and state.current(ticket):
                    yield view(failed, retain_draft=True)
                else:
                    yield tuple(gr.skip() for _ in outputs)

        compare.click(compare_current, inputs=[compare_models, session], outputs=outputs,
                      concurrency_limit=None, api_name="compare_current",
                      show_progress="hidden").then(
            fn=None, js=SCROLL_COMPARISON, queue=False, api_name=False)

        with gr.Column(visible=False):
            api_image = gr.File(type="filepath")
            api_question = gr.Textbox()
            api_models = gr.CheckboxGroup(choices, value=["m1"])
            api_results = gr.HTML()
            api_payload = gr.JSON()
            api_submit = gr.Button("So sánh")
            example_index = gr.Number(value=0, precision=0)
            example_button = gr.Button("Mở ví dụ")
            health_button = gr.Button("Trạng thái")
            health_output = gr.JSON()
        api_submit.click(predict, inputs=[api_image, api_question, api_models],
                         outputs=[api_results, api_payload], api_name="compare",
                         concurrency_limit=None)
        example_button.click(choose_example, inputs=[example_index, session], outputs=outputs,
                             queue=False, api_name="example", show_progress="hidden")
        def health_payload():
            current = runtime_state or status_payload(
                "live" if ready else "configuration_missing",
                "service_ready" if ready else "backend_not_configured",
                "GPU sẵn sàng để hỏi ảnh mới." if ready
                else "Chưa cấu hình phiên GPU; chỉ xem kết quả đã lưu.",
            )
            return {"schema": "vqa_demo_health_v1",
                    "mode": "live" if current["status"] == "live" else "results_only",
                    "ready": current["status"] == "live", **current,
                    "models": list(registry["models"]),
                    "model_id": registry.get("model_id"),
                    "model_revision": registry.get("model_revision"),
                    "demo_decoding_profile": registry.get(
                        "demo_decoding_profile", "original")}

        health_button.click(health_payload,
                            outputs=health_output, queue=False, api_name="health")
    return demo.queue(max_size=8, default_concurrency_limit=1)


def result_payload(data, question, service, results):
    return {
        "question": question,
        "image_sha256": hashlib.sha256(data).hexdigest(),
        "runtime": service.info(),
        "results": results,
    }


MODEL_LABELS = {
    "m0": "M0 — Mô hình gốc",
    "m1": "M1 — Học có giám sát",
    "m2": "M2 — Học phản hồi ưu tiên",
    "m3": "M3 — Học ưu tiên DPO",
    "m4": "M4 — DPO giữ đáp án",
}

SHOW_PICTURE = """() => {
  document.querySelector('#picture-view-button')?.click();
}"""

SCROLL_COMPARISON = """() => {
  document.querySelector('#image-comparison-view-button')?.click();
  if (window.matchMedia('(max-width: 760px)').matches) {
    document.querySelector('#image-panel').scrollIntoView({block: 'start'});
  }
}"""

CHAT_SETUP = """() => {
  document.documentElement.lang = 'vi';
  const root = document.querySelector('.gradio-container');
  const labels = {
    'Upload a file': 'Đính kèm ảnh', 'Submit': 'Gửi câu hỏi',
    'Toggle Sidebar': 'Đóng hoặc mở thanh bên', 'Copy message': 'Sao chép câu trả lời',
    'Remove file': 'Bỏ ảnh', 'Remove this file': 'Bỏ tệp', 'Fullscreen': 'Xem ảnh lớn'
  };
  const labelControls = () => {
    root.querySelectorAll('button[aria-label]').forEach(button => {
      const translated = labels[button.getAttribute('aria-label')];
      if (translated) {
        button.setAttribute('aria-label', translated);
        button.setAttribute('title', translated);
      }
    });
    const input = root.querySelector('#chat-composer textarea');
    if (input) input.setAttribute('aria-label', 'Câu hỏi về ảnh');
    root.querySelectorAll('#example-gallery .thumbnail-item').forEach(button => {
      const caption = button.querySelector('.caption-label');
      if (caption) {
        button.setAttribute('aria-label', 'Xem ví dụ: ' + caption.textContent);
        button.querySelector('img')?.setAttribute('alt', caption.textContent);
      }
    });
  };
  labelControls();
  new MutationObserver(labelControls).observe(root, {childList: true, subtree: true});
  const feed = root.querySelector('#chat-feed');
  const conversation = root.querySelector('#conversation');
  let previous = '';
  const revealReply = () => {
    const replies = conversation.querySelectorAll('[data-testid="bot"]');
    const reply = replies[replies.length - 1];
    if (!reply) return;
    const bottom = reply.getBoundingClientRect().bottom - feed.getBoundingClientRect().top;
    feed.scrollTop += bottom - feed.clientHeight + 16;
  };
  new ResizeObserver(() => requestAnimationFrame(revealReply)).observe(feed);
  new MutationObserver(() => {
    const signature = conversation.textContent;
    if (signature === previous) return;
    previous = signature;
    requestAnimationFrame(revealReply);
    conversation.querySelectorAll('img').forEach(img => {
      if (!img.complete) img.addEventListener('load', revealReply, {once: true});
    });
  }).observe(conversation, {childList: true, subtree: true, characterData: true});
  root.addEventListener('keydown', event => {
    if (event.target.matches('#chat-composer textarea') && event.key === 'Enter'
        && (event.isComposing || event.keyCode === 229)) event.stopImmediatePropagation();
  }, true);
}"""


def navigation_script(target):
    button = {"chat": "chat-view", "results": "saved-view", "project": "project-view"}[target]
    return """() => {
      const root = document.querySelector('.gradio-container');
      root.querySelector('#%s-button').click();
      if ('%s' === 'chat') root.querySelector('#picture-view-button')?.click();
      root.querySelectorAll('#workspace-nav button').forEach(button => {
        button.setAttribute('aria-pressed', String(button.id === 'nav-%s'));
      });
    }""" % (button, target, target)


def comparison_markup(data, static):
    """Use the same markup and renderer as the standalone results page."""
    page = (Path(static) / "comparison.html").read_text("utf-8")
    body = page.split('<body class="comparison-page">', 1)[1].split("</body>", 1)[0]
    script = (Path(static) / "comparison.js").read_text("utf-8")
    return '<div class="comparison-page embedded-study">' + body + "</div>", data, script


def export_documents(session):
    from PIL import Image

    from vqa_explanation.demo import conversation as chats

    case = chats.export_case(session)
    chat = chats.active_chat(session)
    image = ""
    try:
        if chat["origin"] == "saved":
            with Image.open(chat["image"]) as preview:
                buffer = BytesIO()
                preview.convert("RGB").save(buffer, format="PNG")
                data = buffer.getvalue()
        else:
            data = read_image(chat["image"])
        mime = "image/jpeg" if data.startswith(b"\xff\xd8\xff") else "image/png"
        image = '<img alt="Ảnh của lượt gần nhất" src="data:' + mime + ';base64,' + (
            base64.b64encode(data).decode("ascii")) + '">'
    except (DemoError, OSError):
        image = "<p>Ảnh không còn trong phiên; dữ liệu trả lời vẫn được giữ bên dưới.</p>"
    content = ['<h1>Phiên hỏi đáp ảnh</h1>', image,
               '<p>Ảnh hiển thị thuộc lượt gần nhất. Các lượt trước có thể dùng ảnh khác; '
               'mã ảnh được giữ trong tệp JSON.</p>']
    for title, records in (("Hỏi đáp", case["answers"]), ("Đối chiếu", case["comparisons"])):
        if records:
            content.append('<h2>' + title + '</h2>')
        for record in records:
            content.append('<h3>' + html.escape(record.get("question", "")) + '</h3>')
            if record.get("results"):
                content.append(render_results(record["results"]))
            elif record.get("error"):
                content.append('<p>' + html.escape(record["error"]) + '</p>')
    style = ('body{font:16px/1.6 system-ui,sans-serif;color:#18262e;max-width:960px;'
             'margin:32px auto;padding:0 24px}img{max-width:100%;max-height:480px;'
             'object-fit:contain}article{border:1px solid #dbe2e6;padding:20px;'
             'margin:16px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}'
             '.result-label,.result-note{color:#465763;font-size:14px}'
             '.result-answer{font-size:20px;font-weight:600}'
             '@media print{details{display:block}body{max-width:none;margin:0}}')
    page = ('<!doctype html><html lang="vi"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Phiên hỏi đáp ảnh</title><style>' + style + '</style><body>'
            + ''.join(content) + '<p>' + html.escape(case["note"]) + '</p></body></html>')
    name = "vqa_" + chat["id"][:8]
    return {name + ".html": page,
            name + ".json": json.dumps(case, ensure_ascii=False, indent=2)}
