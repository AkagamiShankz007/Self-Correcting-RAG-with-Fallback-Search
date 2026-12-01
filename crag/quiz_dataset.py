import json
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen


DATASET = "fauzanrrizky/generate-quiz-dataset"


def parse_quiz(row):
    marker = re.search(r"\bMaterial:\s*", row["prompt"], re.I)
    if not marker or not (material := row["prompt"][marker.end():].strip()):
        raise ValueError("This row has no identifiable source material.")
    cases = []
    for block in re.split(r"(?im)^\s*Question\s+\d+\s*:\s*", row["response"])[1:]:
        parts = re.split(r"\bAnswer\s+Key\s*:\s*", block, maxsplit=1, flags=re.I)
        if len(parts) != 2 or not all(part.strip() for part in parts):
            raise ValueError("This quiz has an incomplete question or answer key.")
        cases.append((parts[0].strip(), parts[1].strip()))
    if not cases:
        raise ValueError("No numbered quiz questions were found in this row.")
    return material, cases


def load_quiz(split, position):
    query = urlencode({"dataset": DATASET, "config": "default", "split": split,
                       "offset": position, "length": 1})
    try:
        with urlopen("https://datasets-server.huggingface.co/rows?" + query, timeout=30) as response:
            rows = json.load(response)["rows"]
    except HTTPError as error:
        raise ValueError(f"Hugging Face returned HTTP {error.code} for split '{split}'. Check the split or try again.") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError("Could not reach Hugging Face. Check your connection and retry indexing.") from error
    if not rows:
        raise ValueError(f"Row {position + 1} is beyond the end of {split}.")
    return parse_quiz(rows[0]["row"])
