from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
TOPICS = ROOT / "topics"
REQUIRED_MARKERS = ("# ", "原始报告", "论文", "评测")
FORMULA_RE = re.compile(
    r"<!-- formula-latex\n(?P<latex>.*?)\n-->\n\n!\[(?P<label>[^]]*)]\((?P<path>[^)]+\.png)\)",
    re.DOTALL,
)
LINK_RE = re.compile(r"\[[^]]*]\(([^)]+)\)")


def main() -> int:
    errors: list[str] = []
    model_dirs = sorted(path for path in MODELS.iterdir() if path.is_dir())
    if not model_dirs:
        errors.append("models/ 下没有模型目录")

    for model_dir in model_dirs:
        markdown_files = sorted(model_dir.glob("*.md"))
        pdf_files = sorted(model_dir.glob("*.pdf"))
        if len(markdown_files) != 1:
            errors.append(f"{model_dir.name}: 应有 1 个 Markdown，实际 {len(markdown_files)} 个")
        if len(pdf_files) != 1:
            errors.append(f"{model_dir.name}: 应有 1 个 PDF，实际 {len(pdf_files)} 个")
        if len(markdown_files) == 1 and len(pdf_files) == 1:
            if markdown_files[0].stem != pdf_files[0].stem:
                errors.append(f"{model_dir.name}: Markdown 与 PDF 文件名不一致")

        for markdown in markdown_files:
            text = markdown.read_text(encoding="utf-8")
            for marker in REQUIRED_MARKERS:
                if marker not in text:
                    errors.append(f"{markdown.relative_to(ROOT)}: 缺少标记 {marker!r}")
            if not re.search(r"https://(?:arxiv\.org|github\.com|huggingface\.co)/", text):
                errors.append(f"{markdown.relative_to(ROOT)}: 未发现一手来源链接")
            # Literal tags are safe inside fenced or inline code. Only reject
            # unescaped tags in prose, where Markdown renderers may consume
            # them as HTML and hide the example from readers.
            prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
            prose = re.sub(r"`[^`]*`", "", prose)
            if "<think>" in prose or "</think>" in prose:
                errors.append(f"{markdown.relative_to(ROOT)}: 原始 think 标签应转义，避免被 Markdown 当作 HTML")
            if "$$" in text:
                errors.append(f"{markdown.relative_to(ROOT)}: 不应依赖 $$ 数学渲染，请使用仓库内 PNG 公式")
            for match in FORMULA_RE.finditer(text):
                formula_path = markdown.parent / match.group("path")
                if not formula_path.is_file():
                    errors.append(f"{markdown.relative_to(ROOT)}: 缺少公式图片 {match.group('path')}")

    # 每个专题目录必须有一份 README.md 作为正文。
    if TOPICS.is_dir():
        topic_dirs = sorted(path for path in TOPICS.iterdir() if path.is_dir())
        for topic_dir in topic_dirs:
            if not (topic_dir / "README.md").is_file():
                errors.append(f"{topic_dir.relative_to(ROOT)}: 专题目录缺少 README.md")

    # 全仓库 Markdown 的本地相对链接必须指向存在的目标。
    for markdown in sorted(ROOT.rglob("*.md")):
        if ".git" in markdown.parts:
            continue
        text = markdown.read_text(encoding="utf-8")
        prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        prose = re.sub(r"`[^`]*`", "", prose)
        for match in LINK_RE.finditer(prose):
            target = match.group(1).strip().strip("<>").split("#")[0].split("?")[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            if not (markdown.parent / target).resolve().exists():
                errors.append(f"{markdown.relative_to(ROOT)}: 断链 {target}")

    if errors:
        print("Repository check failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    topic_count = len([p for p in TOPICS.iterdir() if p.is_dir()]) if TOPICS.is_dir() else 0
    print(f"Repository check passed: {len(model_dirs)} model directories, {topic_count} topics")
    return 0


if __name__ == "__main__":
    sys.exit(main())
