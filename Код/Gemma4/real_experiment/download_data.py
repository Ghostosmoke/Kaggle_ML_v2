import json
import pathlib
import time
import urllib.request

out = pathlib.Path("real_experiment/data/swebench_lite_test.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)

rows = []
offset = 0
total = None
while True:
    url = (
        "https://datasets-server.huggingface.co/rows"
        "?dataset=princeton-nlp%2FSWE-bench_Lite&config=default&split=test"
        f"&offset={offset}&length=100"
    )
    data = json.load(urllib.request.urlopen(url, timeout=120))
    total = data["num_rows_total"]
    rows.extend(item["row"] for item in data["rows"])
    print(offset, len(rows), total)
    offset += 100
    if offset >= total:
        break
    time.sleep(1)

out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
print("saved", out, len(rows))
