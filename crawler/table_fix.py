"""교육과정 이수기준표 PDF -> 행 단위 '열 이름 값' 텍스트.

PDF 의 표는 사선(해당 없음) 칸과 일부만 그려진 세로선 때문에 일반 표 추출에서 여러 셀이 뭉친다.
머리글 셀들의 x 경계로 열을 정의하고, 데이터 행의 단어를 x 중심 좌표로 열에 배정한다.
사용: python crawler_table_fix.py <pdf> <out.txt>
"""
import re
import sys

import pdfplumber


def clean(s):
    return re.sub(r"\s+", "", s or "")


def page_rows(page, title):
    tables = page.find_tables()
    if not tables:
        return [], title
    t = max(tables, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
    tx0, ty0, tx1, ty1 = t.bbox
    inside = [w for w in words if tx0 - 1 <= (w["x0"] + w["x1"]) / 2 <= tx1 + 1 and ty0 - 1 <= w["top"] <= ty1 + 1]
    # 데이터 시작: 표 안에서 처음 나오는 순수 숫자 단어의 행
    nums = [w for w in inside if re.fullmatch(r"\d{1,3}", w["text"])]
    if not nums:
        return [], title
    data_top = min(w["top"] for w in nums) - 2
    # 열 경계: 머리글 영역 셀들의 x 경계 + 표 양끝
    edges = {round(tx0), round(tx1)}
    for row in t.rows:
        for c in row.cells:
            if c:   # 머리글 + 데이터 행 셀 경계 (학부/학과 경계는 데이터 행에만 있음)
                edges.add(round(c[0])); edges.add(round(c[2]))
    edges = sorted(edges)
    merged = [edges[0]]
    for e in edges[1:]:
        if e - merged[-1] > 6:
            merged.append(e)
    cols = list(zip(merged[:-1], merged[1:]))

    def col_of(x):
        for i, (a, b) in enumerate(cols):
            if a <= x < b:
                return i
        return len(cols) - 1

    # 머리글 라벨: 각 열 x 범위에 걸친 머리글 단어를 위에서 아래로
    head_words = [w for w in inside if w["top"] < data_top]
    labels = []
    for a, b in cols:
        ws = [w for w in head_words if a - 1 <= (w["x0"] + w["x1"]) / 2 <= b + 1]
        # 넓은 상위 머리글(여러 열에 걸침)은 단어 위치가 해당 열 밖일 수 있어 셀 기준으로 보완
        lab = []
        for row in t.rows:
            for c in row.cells:
                if c and c[3] <= data_top + 2 and c[0] - 1 <= a and c[2] + 1 >= b:
                    txt = clean(page.crop(c).extract_text())
                    if txt and txt not in lab:
                        lab.append(txt)
        if not lab:
            lab = [clean(w["text"]) for w in sorted(ws, key=lambda w: w["top"])]
        labels.append("/".join(lab))

    # 이름 열(학부, 학과): 여러 행에 걸친 병합 셀을 통째로 읽는다
    name_cells = {0: [], 1: []}
    for row in t.rows:
        for c in row.cells:
            if not c or c[3] <= data_top + 3:
                continue
            for i in (0, 1):
                a, b = cols[i]
                if abs(c[0] - a) < 4 and abs(c[2] - b) < 4:
                    name_cells[i].append((c[1], c[3], clean(page.crop(c).extract_text())))
                elif i == 0 and abs(c[0] - cols[0][0]) < 4 and abs(c[2] - cols[1][1]) < 4:
                    # 학부·학과가 한 셀로 합쳐진 행
                    txt = clean(page.crop(c).extract_text())
                    name_cells[0].append((c[1], c[3], "")); name_cells[1].append((c[1], c[3], txt))

    def name_at(i, y):
        for y0, y1, txt in name_cells[i]:
            if y0 - 1 <= y <= y1 + 1:
                return txt
        return ""

    ys = sorted({round(r.bbox[1]) for r in t.rows if r.bbox[3] > data_top + 3} | {round(t.bbox[3])})
    # 모든 열의 병합 데이터 셀(여러 행에 걸친 값, 예: 졸업학점 130)
    span_cells = {}
    for row in t.rows:
        for c in row.cells:
            if not c or c[3] <= data_top + 3:
                continue
            for i, (a, b) in enumerate(cols):
                if i >= 2 and abs(c[0] - a) < 4 and abs(c[2] - b) < 4:
                    span_cells.setdefault(i, []).append((c[1], c[3], clean(page.crop(c).extract_text())))
    def cols_spanned(c):
        return [i for i, (a, b) in enumerate(cols) if a >= c[0] - 3 and b <= c[2] + 3]

    def short(lab):
        return lab.replace("전공(필수포함)/", "전공/")

    # 데이터 행별 셀
    row_cells = {}
    for row in t.rows:
        for c in row.cells:
            if c and c[3] > data_top + 3:
                row_cells.setdefault(round(c[1]), []).append(c)
    # 2025 형식(이수요건 열이 있는 표)은 사선 칸 때문에 셀 병합이 부정확 -> 단어 위치로 열 배정
    positional = any("이수요건" in l for l in labels)
    out = []
    for y0, y1 in zip(ys[:-1], ys[1:]):
        yc = (y0 + y1) / 2
        vals = {}
        # 이 행의 y 범위를 덮는 모든 셀(병합 셀 포함)
        cover = [c for cl in row_cells.values() for c in cl if c[1] - 1 <= yc <= c[3] + 1]
        for c in cover:
            span = cols_spanned(c)
            if not span or min(span) < 2:
                continue
            ws = [w for w in inside if c[0] - 1 <= (w["x0"] + w["x1"]) / 2 <= c[2] + 1
                  and c[1] - 1 <= (w["top"] + w["bottom"]) / 2 <= c[3] + 1]
            # 병합 셀이 여러 행에 걸치면 셀 전체의 값, 아니면 이 행 범위의 단어만
            if (c[3] - c[1]) <= (y1 - y0) + 3:
                ws = [w for w in ws if y0 - 1 <= (w["top"] + w["bottom"]) / 2 < y1 + 1]
            if not ws:
                continue
            nums = [w for w in ws if re.fullmatch(r"\d{1,3}", w["text"])]
            if positional or (len(span) > 1 and len(nums) >= 2):
                # 사선 칸 때문에 뭉친 셀: 숫자별로 x 위치의 열에 배정
                for w in ws:
                    i = col_of((w["x0"] + w["x1"]) / 2)
                    vals[i] = (vals.get(i, "") + w["text"])
            else:
                txt = clean(" ".join(w["text"] for w in sorted(ws, key=lambda w: (w["top"], w["x0"]))))
                key = tuple(span)
                vals[key] = txt
        dept, major = name_at(0, yc), name_at(1, yc)
        name = " ".join(x for x in (dept, major) if x)
        def label(k):
            if isinstance(k, tuple):
                labs = [short(labels[i]) for i in k]
                # 공통 접두어 정리: 교양/교양심화 + 교양/교양선택 -> 교양/교양심화+교양선택
                pre = labs[0].rsplit("/", 1)[0] if "/" in labs[0] else ""
                if len(labs) > 1 and pre and all(l.startswith(pre + "/") for l in labs):
                    return pre + "/" + "+".join(l[len(pre) + 1:] for l in labs)
                return "+".join(labs)
            return short(labels[k])
        order = sorted(vals, key=lambda k: k[0] if isinstance(k, tuple) else k)
        parts = [f"{label(k)} {vals[k]}" for k in order if vals[k]]
        if parts and name:
            out.append(f"[{title}] {name}: " + ", ".join(parts))
    return out, title


def main(pdf_path, out_path):
    lines, title = [], "교육과정 이수 기준표"
    with pdfplumber.open(pdf_path) as pdf:
        for p in pdf.pages:
            text = p.extract_text() or ""
            m = re.search(r"(?m)^\s*\d+\.\s*([^\n]*이수\s*기준표[^\n]*)", text)
            if m:
                title = re.sub(r"\s+", " ", m.group(1)).strip()
                if title == "교육과정 이수 기준표":
                    title = "2025학년도 이후 입학자 교육과정 이수 기준표"
            rows, title = page_rows(p, title)
            lines.extend(rows)
            # 표 아래 주석(※) 보존
            for ln in text.split("\n"):
                if ln.strip().startswith(("※", "*", "주)")):
                    lines.append(f"[{title}] {ln.strip()}")
    open(out_path, "w", encoding="utf-8").write("\n".join(lines))
    print(len(lines), "lines")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
