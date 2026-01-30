import json
import re
from typing import Any, Optional, Union, List, Optional, Literal

def safe_json_loads(raw: str) -> Optional[Union[dict, list]]:
    """
    Robust JSON extractor for LLM output.
    - Detect fenced code blocks ```json ... ```
    - Extract first valid {...} or [...]
    - Strip comments, markdown, and trailing text
    """
    if not raw or not raw.strip():
        return None

    text = raw.strip()

    # ---------- 1) 找 fenced block: ```json ... ``` ----------
    fenced = re.search(r"```json(.*?)```", text, flags=re.S | re.I)
    if fenced:
        candidate = fenced.group(1).strip()
        try:
            return json.loads(candidate)
        except Exception:
            pass  # fallback

    # ---------- 2) 找第一个 { ... } ----------
    brace = re.search(r"\{.*\}", text, flags=re.S)
    if brace:
        candidate = brace.group(0)
        try:
            return json.loads(candidate)
        except Exception:
            pass

    # ---------- 3) 找第一个 [ ... ] ----------
    arr = re.search(r"$begin:math:display$.*$end:math:display$", text, flags=re.S)
    if arr:
        candidate = arr.group(0)
        try:
            return json.loads(candidate)
        except Exception:
            pass
        
    # -------- 1) Extract inside <solution>...</solution> --------
    sol = re.search(r"<solution>(.*?)</solution>", text, flags=re.S)
    if sol:
        text = sol.group(1).strip()
        # 尝试解析 <solution> 中的 JSON
        try:
            return json.loads(text)
        except Exception:
            pass

        # 处理非 JSON 的 <solution> 内容，例如 [ANSWER]C[/ANSWER]
        answer_match = re.search(r"\[ANSWER\](.*?)\[/ANSWER\]", text, flags=re.S)
        if answer_match:
            return {"answer": answer_match.group(1).strip()}

    # -------- 2) Find JSON object candidates --------
    candidates = re.findall(r"\{[\s\S]*?\}", text)
    if not candidates:
        return None

    for cand in candidates:
        fixed = (
            cand.replace("True", "true")
                .replace("False", "false")
                .replace("None", "null")
        )
        try:
            return json.loads(fixed)
        except Exception:
            pass
    # ---------- 4) 完全失败 ----------
    return None

_STEP_LINE = re.compile(
    r'^(\s*)(\d+)\.\s*\[( |✓|✗)\]\s*(.*)$',
    re.UNICODE
)


def parse_checklist(plan_text: str) -> List[dict]:
    """
    把 checklist 文本解析成 list:
    [{'idx': 0, 'mark': ' ', 'text': '...', 'lineno': 3}, ...]
    """
    out: List[dict] = []
    for i, line in enumerate(plan_text.splitlines(), start=1):
        m = _STEP_LINE.match(line)
        if not m:
            continue
        indent, num, mark, text = m.groups()
        out.append(
            {
                "idx": int(num) - 1,   # 逻辑上从 0 开始
                "mark": mark,
                "text": text.strip(),
                "indent": indent,
                "lineno": i,
            }
        )
    return out


def first_unchecked(steps: List[dict]) -> Optional[int]:
    """返回第一个 mark == ' ' 的步骤 idx（0-based），若全都已打勾则返回 None"""
    for s in steps:
        if s["mark"] == " ":
            return s["idx"]
    return None


def mark_step(
    plan_text: str,
    step_index: int,
    mark: Literal[" ", "✓", "✗"],
    note: Optional[str] = None,
) -> str:
    """
    将第 step_index 个主步骤的 [ ] 改为指定 mark，并可在其后插入一行 `- note`。
    保持幂等：同样 note 不重复插。
    """
    lines = plan_text.splitlines()
    target_line_idx = None
    seen = 0

    # 先找对应的 N. [ ] 行
    for i, line in enumerate(lines):
        m = _STEP_LINE.match(line)
        if not m:
            continue
        indent, num, old_mark, text = m.groups()
        if seen == step_index:
            target_line_idx = i
            break
        seen += 1

    if target_line_idx is None:
        return plan_text

    m = _STEP_LINE.match(lines[target_line_idx])
    indent, num, old_mark, text = m.groups()
    if old_mark != mark:
        lines[target_line_idx] = f"{indent}{num}. [{mark}] {text}"

    if note:
        note = note.strip()
        bullet = f"{indent}  - {note}"
        insert_pos = target_line_idx + 1
        # 在现有子项之前插入，避免重复
        while insert_pos < len(lines) and lines[insert_pos].lstrip().startswith(("-", "•")):
            if lines[insert_pos].strip() == bullet.strip():
                return "\n".join(lines)
            insert_pos += 1
        lines.insert(insert_pos, bullet)

    return "\n".join(lines)