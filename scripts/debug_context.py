import json
import sys

path = sys.argv[1]

empty_count = 0
total = 0

with open(path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        row = json.loads(line)
        context = row.get("used_context", "")

        total += 1

        if not context or len(context.strip()) == 0:
            empty_count += 1
            if empty_count <= 5:
                print(f"[EMPTY] Example {i}:")
                print("Q:", row.get("question"))
                print("Context:", repr(context))
                print()

print(f"Total: {total}")
print(f"Empty contexts: {empty_count}")
print(f"Empty ratio: {empty_count/total:.2%}")