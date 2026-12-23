import json
import rag

for i, it in enumerate(json.load(open("eval_questions.json", encoding="utf-8")), 1):
    if it.get("out_of_scope"):
        continue
    try:
        q, res = rag.retrieve(it["q"], it.get("year", "2025-2026"))
        rag.generate(q, res)
        print(i, "OK", flush=True)
    except Exception as e:
        print(i, "ERREUR:", it["q"], "\n", e)
        break