"""Convert article/linkedin_article.md (default) into a copy-paste-friendly HTML page for the LinkedIn article editor.

LinkedIn articles accept rich text (headings, bold, italic, lists, links) pasted from a browser,
but no Markdown, tables or reliably pasted images.

Usage:  python src/to_linkedin.py   ->  article/linkedin_article.html; open it in a browser, copy, paste.
"""
import re
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "article" / "linkedin_article.md"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".html")
md = src.read_text(encoding="utf-8")

# 1. title: LinkedIn has a separate headline field
title = re.search(r"^# (.+)$", md, re.M).group(1)
md = re.sub(r"^# .+\n", "", md, count=1, flags=re.M)

# 2. drop the internal notes section, the draft note and horizontal rules
md = re.sub(r"^## Notes for later.*\Z", "", md, flags=re.M | re.S)
md = re.sub(r"^\*Draft v\d+\b.*\*\s*$", "", md, flags=re.M)
md = re.sub(r"^---\s*$", "", md, flags=re.M)

# 3. images -> visible placeholders
n = 0


def img(m):
    global n
    n += 1
    return f"\n\n[[IMAGE {n}: {Path(m.group(2)).name}  ({m.group(1)})]]\n\n"


md = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", img, md)

# 4. tables -> bullet lists ("Row: col1 value, col2 value")
def table(m):
    rows = [r.strip().strip("|").split("|") for r in m.group(0).strip().splitlines()]
    head = [c.strip() for c in rows[0]]
    lines = []
    for r in rows[2:]:
        cells = [c.strip() for c in r]
        parts = [f"{h}: {c}" for h, c in zip(head[1:], cells[1:]) if h]
        lines.append(f"* **{cells[0]}:** " + "; ".join(parts))
    return "\n" + "\n".join(lines) + "\n\n"  # restore the blank line the regex consumed


md = re.sub(r"(?:^\|.*\|\s*\n){3,}", table, md, flags=re.M)

# 5. Python-Markdown needs a blank line before a list that follows a paragraph
md = re.sub(r"(?m)^((?!\s*(?:[*-]|\d+\.)\s).*\S.*)\n(?=(?:[*-]|\d+\.) )", r"\1\n\n", md)

# 6. [TBD] markers stay visible
body = markdown.markdown(md, extensions=["sane_lists"])
body = re.sub(r"<p>\[\[(IMAGE [^\]]+)\]\]</p>",
              r'<p class="ph">\1</p>', body)
body = body.replace("<p>[TBD", '<p class="tbd">[TBD')

html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>LinkedIn article: copy and paste</title>
<style>
  body {{ font-family: Georgia, serif; max-width: 720px; margin: 2rem auto; line-height: 1.55; color: #191919; padding: 0 1rem; }}
  .howto {{ font-family: system-ui, sans-serif; font-size: 14px; background: #eef4fc; border: 1px solid #257de0;
           padding: 0.8rem 1rem; border-radius: 6px; margin-bottom: 2rem; }}
  .title {{ font-family: system-ui, sans-serif; font-size: 26px; font-weight: 700; margin-bottom: 2rem; }}
  .ph {{ font-family: system-ui, sans-serif; background: #fff4d6; border: 1px dashed #d28e05; padding: 0.5rem 0.8rem; }}
  .tbd {{ background: #fde8e8; padding: 0.3rem 0.6rem; }}
  code {{ font-family: Consolas, monospace; }}
</style></head><body>
<div class="howto"><b>How to use (this box is not part of the article):</b><br>
1. Copy the headline below into LinkedIn's <i>Title</i> field.<br>
2. Select the article text from the abstract to the end, copy with Ctrl+C, paste with Ctrl+V into the LinkedIn editor.<br>
3. Each yellow box marks a figure: click there in LinkedIn, insert the PNG from <code>article/figures/</code>, then delete the yellow line.<br>
4. Red boxes are still to be done.</div>
<div class="title">{title}</div>
<div id="article">
{body}
</div></body></html>
"""
out.write_text(html, encoding="utf-8")
print(f"{out}  |  {n} image placeholders  |  title: {title}")
