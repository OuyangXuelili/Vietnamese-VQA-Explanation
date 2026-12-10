"""Session-only conversations for image questions."""

import html
import re
from copy import deepcopy
from threading import RLock
from uuid import uuid4

from vqa_explanation.demo.service import DemoError
from vqa_explanation.inference.output_quality import display_output_text, output_warning

MAX_CHATS = 8
MAX_TURNS = 20


def result_text(item, *, saved=False):
    def plain(text):
        return re.sub(r"([\\`*_{}\[\]()#+.!|>])", r"\\\1", html.escape(text, quote=False))

    answer = plain(display_output_text(item.get("answer"), "(Đáp án rỗng)"))
    explanation = plain(display_output_text(item.get("explanation"), "(Không có giải thích)"))
    text = f"**{answer}**\n\n{explanation}"
    if item.get("warning"):
        text += "\n\nLưu ý: " + plain(item["warning"])
    label = "Kết quả đã lưu" if saved else f'{item["latency_seconds"]:.2f} giây'
    return text + f'\n\n{item["model"].upper()} — {label}'


def empty_session():
    return {"active": None, "chats": [], "failure": None, "draft_image": None}


def active_chat(session):
    return next((chat for chat in session["chats"] if chat["id"] == session["active"]), None)


def new_conversation(session):
    result = deepcopy(session)
    result["active"] = None
    result["draft_image"] = None
    result["failure"] = None
    return result


def select_conversation(session, identity):
    if not any(chat["id"] == identity for chat in session["chats"]):
        raise DemoError("Cuộc trò chuyện không còn trong phiên này.")
    result = deepcopy(session)
    result["active"] = identity
    result["draft_image"] = None
    result["failure"] = None
    return result


def request_image(message, session):
    files = message.get("files") or []
    if len(files) > 1:
        raise DemoError("Mỗi câu hỏi chỉ dùng một ảnh.")
    if files:
        return files[0]
    if session.get("draft_image"):
        return session["draft_image"]
    chat = active_chat(session)
    return chat["image"] if chat and chat.get("origin", "live") == "live" else None


def prepare_turn(session, image, question, model, *, attached):
    result = deepcopy(session)
    chat = active_chat(result)
    if chat is None:
        chat = {"id": uuid4().hex, "title": question[:48], "image": image,
                "model": model, "messages": [], "turns": 0, "payload": None, "payloads": [],
                "origin": "live", "comparisons": [], "comparison": None}
        result["chats"].insert(0, chat)
        result["chats"] = result["chats"][:MAX_CHATS]
        result["active"] = chat["id"]
    if chat["turns"] >= MAX_TURNS:
        raise DemoError("Cuộc trò chuyện đã đủ 20 lượt. Hãy mở cuộc trò chuyện mới.")
    if (attached and image != chat["image"]) or not chat["messages"]:
        chat["messages"].append({"role": "user", "content": {"path": str(image)}})
    chat["messages"].append({"role": "user", "content": question})
    chat["image"], chat["model"] = image, model
    chat["origin"] = "live"
    chat["pending"] = {"image": image, "question": question, "model": model}
    result["failure"] = None
    return result


def complete_turn(session, payload, model):
    results = payload.get("results") or []
    if len(results) != 1 or results[0].get("model") != model:
        raise DemoError("Máy chủ trả kết quả không khớp mô hình đã chọn. Hãy thử lại.")
    item = results[0]
    if item.get("status") != "ok":
        raise DemoError(item.get("error") or "Chưa tạo được câu trả lời. Hãy thử lại.")
    result = deepcopy(session)
    chat = active_chat(result)
    if payload.get("question") != chat["pending"]["question"]:
        raise DemoError("Máy chủ trả kết quả không khớp câu hỏi đã gửi.")
    expected = chat["pending"].get("image_sha256")
    if expected and payload.get("image_sha256") != expected:
        raise DemoError("Máy chủ trả kết quả không khớp ảnh đã gửi.")
    chat["messages"].append({"role": "assistant", "content": result_text(item)})
    chat["payload"] = deepcopy(payload)
    chat["payloads"] = (chat["payloads"] + [deepcopy(payload)])[-MAX_TURNS * 2:]
    chat["last_request"] = {"image": chat["image"], "question": payload["question"],
                            "image_sha256": payload["image_sha256"], "origin": "live"}
    chat["comparison"] = None
    del chat["pending"]
    chat["turns"] += 1
    result["draft_image"] = None
    return result


def details(session):
    chat = active_chat(session)
    return {"answers": deepcopy(chat["payloads"]) if chat else [],
            "comparisons": deepcopy(chat.get("comparisons", [])) if chat else [],
            "last_failure": deepcopy(session.get("failure"))}


def saved_case_payload(group, case, models):
    if not models or any(model not in case["outputs"] for model in models):
        raise DemoError("Ví dụ này chưa có kết quả của mô hình được chọn.")
    return {"mode": "saved", "inference_performed": False,
            "question": case["question"], "question_id": case["question_id"],
            "image_id": case["image_id"], "image_sha256": case["original_image_sha256"],
            "group": group["id"], "results": [
                {**deepcopy(case["outputs"][mid]), "model": mid, "label": mid.upper(),
                 "status": "ok", "warning": output_warning(
                     case["outputs"][mid]["raw_output"], "").strip()} for mid in models]}


def open_example(session, group, case, image):
    model = "m1" if "m1" in case["outputs"] else next(iter(case["outputs"]))
    staged = prepare_turn(new_conversation(session), image, case["question"], model, attached=True)
    payload = saved_case_payload(group, case, [model])
    result = complete_turn(staged, payload, model)
    chat = active_chat(result)
    chat["origin"] = chat["last_request"]["origin"] = "saved"
    chat["example"] = {"group": group["id"], "question_id": case["question_id"]}
    chat["messages"][-1]["content"] = result_text(payload["results"][0], saved=True)
    return result


def record_failure(session, record):
    result = deepcopy(session)
    result["failure"] = deepcopy(record)
    chat = active_chat(result)
    if chat:
        chat["payloads"] = (chat["payloads"] + [deepcopy(record)])[-MAX_TURNS * 2:]
    return result


def record_comparison(session, payload, models):
    result = deepcopy(session)
    chat = active_chat(result)
    if chat is None or "last_request" not in chat:
        raise DemoError("Hãy chọn một ví dụ hoặc gửi câu hỏi trước khi đối chiếu.")
    context = chat["last_request"]
    if (payload.get("question") != context["question"]
            or payload.get("image_sha256") != context["image_sha256"]):
        raise DemoError("Kết quả đối chiếu không khớp ảnh và câu hỏi đang chọn.")
    if [item.get("model") for item in payload.get("results", [])] != list(models):
        raise DemoError("Kết quả đối chiếu không khớp các mô hình đã chọn.")
    chat["comparison"] = deepcopy(payload)
    chat["comparisons"] = (chat["comparisons"] + [deepcopy(payload)])[-MAX_TURNS:]
    result["failure"] = None
    return result


class ConversationSession:
    """Invalidate an in-flight reply when its session changes."""

    def __init__(self, data=None):
        self.data = deepcopy(data) if data is not None else empty_session()
        self.lock = RLock()
        self.revision = 0
        self.operation = None

    def __deepcopy__(self, memo):
        with self.lock:
            return type(self)(deepcopy(self.data, memo))

    def snapshot(self):
        with self.lock:
            return deepcopy(self.data)

    def change(self, transform):
        with self.lock:
            self.data = transform(self.data)
            self.revision += 1
            self.operation = None
            return deepcopy(self.data)

    def begin(self):
        with self.lock:
            self.operation = uuid4().hex
            return (self.revision, self.operation), deepcopy(self.data)

    def commit(self, ticket, data):
        with self.lock:
            if ticket != (self.revision, self.operation):
                return False
            self.data = deepcopy(data)
            return True

    def current(self, ticket):
        with self.lock:
            return ticket == (self.revision, self.operation)


def history_choices(session):
    return [(chat["title"], chat["id"]) for chat in session["chats"]]


def display_messages(session, *, pending=False):
    chat = active_chat(session)
    messages = deepcopy(chat["messages"]) if chat else []
    if pending:
        messages.append({"role": "assistant", "content": "Đang xem ảnh…"})
    return messages


def set_draft_image(session, image):
    result = deepcopy(session)
    result["draft_image"] = image
    return result


def export_case(session):
    chat = active_chat(session)
    if chat is None or not chat.get("last_request"):
        raise DemoError("Chưa có kết quả để lưu. Hãy chọn ví dụ hoặc gửi câu hỏi.")
    return {"schema": "vqa_demo_case_v1", "title": chat["title"], "origin": chat["origin"],
            "answers": deepcopy(chat["payloads"]),
            "comparisons": deepcopy(chat.get("comparisons", [])),
            "last_failure": deepcopy(session.get("failure")),
            "note": "Mỗi câu hỏi được xử lý riêng. Kết quả có thể sai; cần đối chiếu với ảnh."}
