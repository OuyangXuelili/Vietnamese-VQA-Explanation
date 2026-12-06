"""Render a standalone comparison of the frozen image pairs."""

from base64 import b64encode
from html import escape
from pathlib import Path


def render_comparison(target, image_root, pairs, predictions, categories):
    template = Path(__file__).with_name("templates") / "contrast_comparison.html"
    groups = {group: [] for group in categories}
    for index, pair in enumerate(pairs):
        figures = []
        for side, view in enumerate(pair["views"]):
            encoded = b64encode((image_root / view["path"]).read_bytes()).decode("ascii")
            models = []
            for role, rows in predictions.items():
                row = rows[2 * index + side]
                raw = escape(row["raw_output"]) if row["status"] == "ok" else "Lỗi số khi suy luận."
                models.append(f"<details><summary>{role.upper()}</summary><p>{raw}</p></details>")
            answer = escape(view["aliases"][0])
            evidence = escape(view["visual_evidence"])
            label = "AB"[side]
            figures.append(
                f'<figure><img src="data:image/jpeg;base64,{encoded}" loading="lazy" '
                f'alt="Ảnh {label}"><figcaption><span class="side">Ảnh {label}</span>'
                f'<strong>{answer}</strong><p>{evidence}</p>{"".join(models)}</figcaption></figure>'
            )
        group = groups[pair["category"]]
        group.append(
            f'<article><span class="tag">{escape(pair["pair_id"])}</span>'
            f'<h3>{escape(pair["question"])}</h3><div class="images">{"".join(figures)}</div>'
            '</article>'
        )
    nav = "".join(f'<a href="#{key}">{title}</a>' for key, title in categories.items())
    sections = "".join(
        f'<section id="{key}"><h2>{categories[key]}</h2>{"".join(cards)}</section>'
        for key, cards in groups.items()
    )
    state = ("Mở từng mô hình dưới ảnh để đọc đầu ra nguyên văn." if predictions
             else "Trang hiển thị đáp án tham chiếu. Kết quả M1–M4 đang chờ chạy.")
    page = template.read_text("utf-8")
    page = page.replace("RUN_STATUS", state).replace("NAVIGATION", nav)
    page = page.replace("SECTIONS", sections)
    with target.open("x", encoding="utf-8") as destination:
        destination.write(page)
