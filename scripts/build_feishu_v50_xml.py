#!/usr/bin/env python3
"""Convert docs/paper_resispec_cim_v50_zh.md into Feishu-valid XML draft for lark-cli docs +create."""
from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
SRC_DEFAULT = ROOT / "docs/paper_resispec_cim_v50_zh.md"


def xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def format_inline(text: str) -> str:
    tokens: List[str] = []

    def stash(html: str) -> str:
        idx = len(tokens)
        tokens.append(html)
        return f"\x00T{idx}\x00"

    def repl_math(m: re.Match[str]) -> str:
        expr = m.group(1).strip()
        return stash(f"<latex>{xml_escape(expr)}</latex>")

    text = re.sub(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", repl_math, text)

    def repl_code(m: re.Match[str]) -> str:
        return stash(f"<code>{xml_escape(m.group(1))}</code>")

    text = re.sub(r"`([^`]+)`", repl_code, text)

    text = re.sub(r"<br\s*/?>", lambda _m: stash("<br/>"), text)

    def repl_link(m: re.Match[str]) -> str:
        lbl, url = m.group(1), m.group(2)
        if url.startswith("http://") or url.startswith("https://"):
            return stash(f'<a href="{xml_escape(url)}">{xml_escape(lbl)}</a>')
        return lbl

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

    parts = re.split(r"(\*\*.*?\*\*)", text)
    out_parts: List[str] = []
    for p in parts:
        if p.startswith("**") and p.endswith("**") and len(p) > 4:
            inner = p[2:-2]
            inner = re.sub(r"\*([^*]+)\*", lambda m: f"<em>{xml_escape(m.group(1))}</em>", xml_escape(inner))
            out_parts.append(f"<b>{inner}</b>")
        else:
            esc = xml_escape(p)
            esc = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", esc)
            out_parts.append(esc)
    res = "".join(out_parts)

    def unstash(m: re.Match[str]) -> str:
        return tokens[int(m.group(1))]

    return re.sub(r"\x00T(\d+)\x00", unstash, res)


def parse_table(lines: List[str]) -> str:
    rows = []
    for i, ln in enumerate(lines):
        if i == 1 and re.match(r"^\|[\s\-:|]+\|$", ln.strip()):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    if not rows:
        return ""
    ncol = max(len(r) for r in rows)
    head_cells = []
    for c in rows[0] + [""] * (ncol - len(rows[0])):
        content = format_inline(c)
        if "<b>" not in content:
            content = f"<b>{content}</b>"
        head_cells.append(f'<th background-color="light-gray"><p>{content}</p></th>')
    thead = "<thead>\n<tr>\n" + "\n".join(head_cells) + "\n</tr>\n</thead>"

    body_rows = []
    for r in rows[1:]:
        padded = r + [""] * (ncol - len(r))
        tds = [f"<td><p>{format_inline(c)}</p></td>" for c in padded]
        body_rows.append("<tr>\n" + "\n".join(tds) + "\n</tr>")
    tbody = "<tbody>\n" + "\n".join(body_rows) + "\n</tbody>" if body_rows else "<tbody></tbody>"
    return f"<table>\n{thead}\n{tbody}\n</table>"


def convert(
    md: str,
    src_dir: Optional[Path] = None,
    base_dir: Optional[Path] = None,
    skip_first_h1: bool = True,
    emit_first_h1_as_title: bool = False,
    title_override: Optional[str] = None,
) -> str:
    lines = md.splitlines()
    blocks: List[str] = []
    i = 0
    n = len(lines)
    skipped_h1 = False
    eff_base = base_dir if base_dir is not None else ROOT
    eff_src_dir = src_dir if src_dir is not None else (ROOT / "docs")

    while i < n:
        ln = lines[i]
        stripped = ln.strip()
        if not stripped:
            i += 1
            continue

        if stripped == "---":
            blocks.append("<hr/>")
            i += 1
            continue

        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            lvl = len(m_h.group(1))
            htxt = m_h.group(2).strip()
            if skip_first_h1 and lvl == 1 and not skipped_h1:
                # Skip top-level Markdown H1 for docs +create (--title), or emit <title> for docs +update overwrite
                skipped_h1 = True
                if emit_first_h1_as_title:
                    doc_title = title_override.strip() if title_override else htxt
                    blocks.append(f"<title>{format_inline(doc_title)}</title>")
                i += 1
                continue
            tag_lvl = min(4, max(1, lvl - 1)) if skip_first_h1 else min(4, max(1, lvl))
            blocks.append(f"<h{tag_lvl}>{format_inline(htxt)}</h{tag_lvl}>")
            i += 1
            continue

        if stripped.startswith("> "):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip()[1:].strip())
                i += 1
            joined = "\n".join(q_lines)
            if any(k in joined for k in ("声明", "边界", "核心", "隔离", "注", "结论", "审计")):
                is_warn = ("有损" in joined or "边界" in joined or "隔离" in joined)
                bg = "light-yellow" if is_warn else "light-blue"
                bd = "yellow" if is_warn else "blue"
                em = "⚠️" if is_warn else "📌"
                ps = "\n".join(f"<p>{format_inline(ql)}</p>" for ql in q_lines if ql.strip())
                blocks.append(f'<callout background-color="{bg}" border-color="{bd}" emoji="{em}">\n{ps}\n</callout>')
            else:
                ps = "\n".join(f"<p>{format_inline(ql)}</p>" for ql in q_lines if ql.strip())
                blocks.append(f"<blockquote>\n{ps}\n</blockquote>")
            continue

        if stripped.startswith("$$"):
            math_lines = []
            if len(stripped) > 2 and stripped.endswith("$$") and len(stripped) > 4:
                math_lines.append(stripped[2:-2].strip())
                i += 1
            else:
                first_tail = stripped[2:].strip()
                if first_tail:
                    math_lines.append(first_tail)
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                if i < n:
                    end_head = lines[i].strip()[:-2].strip()
                    if end_head:
                        math_lines.append(end_head)
                    i += 1
            formula = "\n".join(math_lines).strip()
            m_tag = re.search(r"\\tag\{([^}]+)\}\s*$", formula)
            if m_tag:
                tag_lbl = m_tag.group(1).strip()
                formula = formula[: m_tag.start()].strip()
                blocks.append(f"<p><latex>{xml_escape(formula)}</latex>  ({xml_escape(tag_lbl)})</p>")
            else:
                blocks.append(f"<p><latex>{xml_escape(formula)}</latex></p>")
            continue

        if stripped.startswith("```"):
            lang = stripped[3:].strip() or "plaintext"
            if lang == "text":
                lang = "plaintext"
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            code_body = xml_escape("\n".join(code_lines))
            cap_attr = ' caption="Algorithm / RTL Specification"' if lang in ("verilog", "plaintext", "python") else ""
            blocks.append(f'<pre lang="{lang}"{cap_attr}><code>{code_body}</code></pre>')
            continue

        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            cap = m_img.group(1).strip()
            rel = m_img.group(2).strip()
            if rel.startswith("file://"):
                p = Path(rel[len("file://"):]).resolve()
            else:
                p = (eff_src_dir / rel).resolve()
                if not p.exists():
                    p = (ROOT / "docs" / rel.lstrip("./")).resolve()
            if p.is_relative_to(eff_base):
                rel_out = str(p.relative_to(eff_base))
            elif p.is_relative_to(ROOT):
                rel_out = str(p.relative_to(ROOT))
            else:
                rel_out = str(p)
            # Feishu accepts a PNG inline and the editable SVG as a file attachment.
            if p.suffix == ".svg":
                preview = Path(rel_out).with_suffix(".png")
                source = Path(rel_out).with_suffix(".editable.svg") if p.with_suffix(".editable.svg").is_file() else Path(rel_out)
                name = "Fig5-D.svg" if p.stem == "fig_hw_raprism_po2_circuit" else p.name
                blocks.append(f'<img path="@./{xml_escape(str(preview))}" align="center" caption="{xml_escape(cap)}"/>')
                blocks.append(f'<p><source path="@./{xml_escape(str(source))}" name="{xml_escape(name)}"/></p>')
            else:
                blocks.append(f'<img path="@./{rel_out}" caption="{xml_escape(cap)}"/>')
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s\-:|]+\|$", lines[i + 1].strip()):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            blocks.append(parse_table(tbl_lines))
            continue

        if stripped.startswith("- "):
            items = []
            while i < n and lines[i].strip().startswith("- "):
                items.append(lines[i].strip()[2:].strip())
                i += 1
            li_xml = "\n".join(f"<li>{format_inline(it)}</li>" for it in items)
            blocks.append(f"<ul>\n{li_xml}\n</ul>")
            continue

        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                items.append(re.sub(r"^\d+\.\s+", "", lines[i].strip()))
                i += 1
            li_xml = "\n".join(f"<li>{format_inline(it)}</li>" for it in items)
            blocks.append(f"<ol>\n{li_xml}\n</ol>")
            continue

        p_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("$$")
                or nxt.startswith("```")
                or nxt.startswith("![")
                or nxt.startswith("|")
                or nxt.startswith("- ")
                or nxt.startswith("> ")
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            p_lines.append(nxt)
            i += 1
        p_text = " ".join(p_lines)
        blocks.append(f"<p>{format_inline(p_text)}</p>")

    return "\n\n".join(blocks) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=SRC_DEFAULT)
    parser.add_argument("--append-md", type=Path, action="append", default=[])
    parser.add_argument("--base-dir", type=Path, default=None)
    parser.add_argument("--include-title", action="store_true")
    parser.add_argument("--title-override", type=str, default=None)
    parser.add_argument("--out", type=Path, default=Path("/tmp/resispec_v50_draft.xml"))
    args = parser.parse_args()

    eff_base = args.base_dir.resolve() if args.base_dir is not None else ROOT
    src_p = args.src.resolve()
    md = src_p.read_text(encoding="utf-8")
    parts = [
        convert(
            md,
            src_dir=src_p.parent,
            base_dir=eff_base,
            skip_first_h1=True,
            emit_first_h1_as_title=args.include_title,
            title_override=args.title_override,
        )
    ]
    for extra in args.append_md:
        ep = extra.resolve()
        parts.append("<hr/>\n" + convert(ep.read_text(encoding="utf-8"), src_dir=ep.parent, base_dir=eff_base, skip_first_h1=False))

    xml_out = "\n".join(parts)
    assert "clover" not in xml_out.lower(), "Forbidden Clover string found in Feishu XML!"
    assert "v5.0" not in xml_out.lower(), "Forbidden version string v5.0 found in Feishu XML!"
    assert "重构核心八问" not in xml_out, "Forbidden draft Q&A section found in Feishu XML!"
    if not args.append_md:
        assert xml_out.count("<img ") == 16, f"Expected 16 images, got {xml_out.count('<img ')}"
        assert xml_out.count("<table>") >= 16, f"Expected >= 16 tables, got {xml_out.count('<table>')}"
    else:
        assert xml_out.count("<img ") == 18, f"Expected 18 images, got {xml_out.count('<img ')}"
        assert xml_out.count("<table>") >= 20, f"Expected >= 20 tables, got {xml_out.count('<table>')}"
    for m in re.finditer(r"<callout\b[^>]*>(.*?)</callout>", xml_out, flags=re.S):
        inner = m.group(1)
        for forbidden in ("<table", "<img", "<pre", "<hr", "<h1", "<h2", "<h3"):
            assert forbidden not in inner, f"Forbidden {forbidden} inside <callout>!"
    # Verify XML well-formedness & image paths relative to eff_base
    ET.fromstring(f"<root>{xml_out}</root>")
    for m_p in re.finditer(r'path="@\./([^"]+)"', xml_out):
        img_file = eff_base / m_p.group(1)
        assert img_file.is_file(), f"Missing image file for Feishu upload: {img_file}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(xml_out, encoding="utf-8")
    print(
        f"Wrote {args.out} ({len(xml_out)} chars, {xml_out.count('<img ')} images, "
        f"{xml_out.count('<table>')} tables, {xml_out.count('<latex>')} formulas)"
    )


if __name__ == "__main__":
    main()
