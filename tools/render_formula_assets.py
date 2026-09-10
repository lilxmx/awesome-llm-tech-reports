from __future__ import annotations

import re
import sys
from io import BytesIO
from pathlib import Path

from matplotlib import mathtext
from matplotlib.font_manager import FontProperties
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FORMULA_RE = re.compile(
    r"<!-- formula-latex\n(?P<latex>.*?)\n-->\n\n!\[(?P<label>[^]]*)]\((?P<path>[^)]+\.png)\)",
    re.DOTALL,
)


def render_markdown(markdown_path: Path) -> int:
    text = markdown_path.read_text(encoding="utf-8")
    count = 0
    for match in FORMULA_RE.finditer(text):
        latex = match.group("latex").strip()
        relative_path = Path(match.group("path"))
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Unsafe formula asset path in {markdown_path}: {relative_path}")
        output_path = markdown_path.parent / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        buffer = BytesIO()
        mathtext.math_to_image(
            f"${latex}$",
            buffer,
            dpi=220,
            format="png",
            prop=FontProperties(size=15),
            color="#172033",
        )
        buffer.seek(0)
        with Image.open(buffer) as rendered:
            formula = rendered.convert("RGBA")
        canvas = Image.new("RGBA", (formula.width + 40, formula.height + 28), "white")
        canvas.alpha_composite(formula, (20, 14))
        canvas.convert("RGB").save(output_path, format="PNG", optimize=True)
        count += 1
    return count


def main() -> int:
    total = 0
    markdown_paths = list(REPORTS.glob("*/*.md"))
    markdown_paths.append(ROOT / "templates" / "report-template.md")
    for markdown_path in sorted(markdown_paths):
        count = render_markdown(markdown_path)
        print(f"{markdown_path.relative_to(ROOT)}: {count} formulas")
        total += count
    print(f"Rendered {total} formula assets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
