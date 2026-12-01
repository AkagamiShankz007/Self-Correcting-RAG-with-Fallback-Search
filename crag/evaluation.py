import csv
from io import StringIO
from time import perf_counter


def read_cases(data):
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig"), newline=""))
    if not {"question", "reference"}.issubset(reader.fieldnames or []):
        raise ValueError("CSV must include question and reference columns.")
    cases = []
    for row in reader:
        question = (row["question"] or "").strip()
        reference = (row["reference"] or "").strip()
        if not question or not reference:
            raise ValueError(f"CSV line {reader.line_num} needs both a question and a reference.")
        cases.append((question, reference))
    if not cases:
        raise ValueError("Add at least one reference question.")
    return cases


def run_cases(pipeline, cases):
    rows = []
    for question, reference in cases:
        start = perf_counter()
        baseline = pipeline.baseline(question)
        middle = perf_counter()
        crag = pipeline.answer(question)
        rows.append({
            "question": question, "reference": reference, "baseline": baseline.text, "crag": crag.text,
            "baseline_seconds": round(middle - start, 3), "crag_seconds": round(perf_counter() - middle, 3),
            "web_searched": crag.web_searched, "route": crag.route, "search_query": crag.search_query,
            "search_status": crag.search_status,
        })
    return rows


def csv_results(rows):
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()
