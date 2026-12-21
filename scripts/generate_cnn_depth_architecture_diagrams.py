#!/usr/bin/env python3
"""Generate a deterministic D4/D8/D12 CNN architecture diagram as SVG."""

from __future__ import annotations

from pathlib import Path


WIDTH = 2400
ROW_HEIGHT = 500
MARGIN_TOP = 90


def esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def text_block(x: float, y: float, lines: list[str], *, size: int = 22, bold: bool = False) -> str:
    weight = "700" if bold else "400"
    spans = []
    start = y - (len(lines) - 1) * size * 0.62
    for index, line in enumerate(lines):
        spans.append(
            f'<tspan x="{x}" y="{start + index * size * 1.25}">{esc(line)}</tspan>'
        )
    return (
        f'<text text-anchor="middle" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" fill="#111">'
        + "".join(spans)
        + "</text>"
    )


def arrow(x1: float, y: float, x2: float) -> str:
    return (
        f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" '
        'stroke="#374151" stroke-width="2.5" marker-end="url(#arrow)"/>'
    )


def stacked_box(x: float, y: float, w: float, h: float, lines: list[str], *, layers: int = 4) -> str:
    parts = []
    for offset in range(layers - 1, 0, -1):
        parts.append(
            f'<rect x="{x - offset * 9}" y="{y + offset * 9}" width="{w}" height="{h}" '
            'rx="8" fill="#ffffff" stroke="#111" stroke-width="2"/>'
        )
    parts.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" '
        'fill="#ffffff" stroke="#111" stroke-width="2.5"/>'
    )
    parts.append(text_block(x + w / 2, y + h / 2, lines, size=19))
    return "".join(parts)


def plain_box(x: float, y: float, w: float, h: float, lines: list[str]) -> str:
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" '
        'fill="#ffffff" stroke="#111" stroke-width="2.5"/>'
        + text_block(x + w / 2, y + h / 2, lines, size=19)
    )


def row(depth_name: str, convs_per_stage: int, top: float) -> str:
    center = top + 275
    box_y = top + 175
    box_h = 190
    x_positions = [55, 300, 565, 830, 1095, 1370, 1615, 1850, 2150]
    widths = [155, 190, 190, 190, 190, 175, 155, 210, 155]

    title = text_block(
        WIDTH / 2,
        top + 42,
        [f"{depth_name}: {convs_per_stage} convolution(s) per stage, four fixed pooling steps"],
        size=28,
        bold=True,
    )
    subtitle = text_block(
        WIDTH / 2,
        top + 82,
        ["Raw/native input; every spectral convolution uses kernel 11"],
        size=19,
    )

    labels = [
        ["INPUT", "10,000 × 1"],
        [f"{convs_per_stage}× Conv + BN", "ReLU, 31 filters", "MaxPool(2)", "5,000 × 31"],
        [f"{convs_per_stage}× Conv + BN", "ReLU, 62 filters", "MaxPool(2)", "2,500 × 62"],
        [f"{convs_per_stage}× Conv + BN", "ReLU, 96 filters", "MaxPool(2)", "1,250 × 96"],
        [f"{convs_per_stage}× Conv + BN", "ReLU, 128 filters", "MaxPool(2)", "625 × 128"],
        ["Channel projection", "Conv1D, k=1", "625 × 15"],
        ["FLATTEN", "9,375"],
        ["DENSE HEAD", "4,927 → 2,785", "→ 1,574"],
        ["OUTPUT", "37 labels", "Sigmoid"],
    ]

    pieces = [title, subtitle]
    for index, (x, w, lines) in enumerate(zip(x_positions, widths, labels)):
        if 1 <= index <= 4:
            pieces.append(stacked_box(x, box_y, w, box_h, lines, layers=5))
        else:
            pieces.append(plain_box(x, box_y, w, box_h, lines))
        if index < len(x_positions) - 1:
            pieces.append(arrow(x + w + 8, center, x_positions[index + 1] - 18))
    return "".join(pieces)


def main() -> None:
    output_dir = Path("outputs/raw_nmr_cnn_depth_architecture")
    output_dir.mkdir(parents=True, exist_ok=True)
    height = MARGIN_TOP + ROW_HEIGHT * 3 + 40
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}">
<defs>
  <pattern id="grid" width="25" height="25" patternUnits="userSpaceOnUse">
    <path d="M 25 0 L 0 0 0 25" fill="none" stroke="#d9dee5" stroke-width="1"/>
  </pattern>
  <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth">
    <path d="M0,0 L0,6 L9,3 z" fill="#374151"/>
  </marker>
</defs>
<rect width="100%" height="100%" fill="#fbfcfd"/>
<rect width="100%" height="100%" fill="url(#grid)"/>
{text_block(WIDTH / 2, 42, ["Raw 10,000-point CNN depth ablation"], size=34, bold=True)}
{row("D4", 1, MARGIN_TOP)}
<line x1="40" y1="{MARGIN_TOP + ROW_HEIGHT}" x2="2360" y2="{MARGIN_TOP + ROW_HEIGHT}" stroke="#94a3b8" stroke-width="2"/>
{row("D8", 2, MARGIN_TOP + ROW_HEIGHT)}
<line x1="40" y1="{MARGIN_TOP + ROW_HEIGHT * 2}" x2="2360" y2="{MARGIN_TOP + ROW_HEIGHT * 2}" stroke="#94a3b8" stroke-width="2"/>
{row("D12", 3, MARGIN_TOP + ROW_HEIGHT * 2)}
</svg>'''
    output = output_dir / "cnn_depth_ablation_d4_d8_d12.svg"
    output.write_text(svg, encoding="utf-8")
    print(output.resolve())


if __name__ == "__main__":
    main()
