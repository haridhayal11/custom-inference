"""Speed test where the model repeats most of a file from the prompt.

edit.py <url> <label> [seeds]
"""
import pathlib
import sys

from client import ask

HERE = pathlib.Path(__file__).parent
END = " Return the complete updated file, nothing else."
TASKS = {
    "edit code": ("edit_input.txt", "Add a --timeout option instead of the fixed 300 seconds." + END),
    "edit json": ("prompts.json", 'Add a field "lang": "en" to every entry.' + END),
}


def main():
    url, label = sys.argv[1], sys.argv[2]
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    for name, (file, task) in TASKS.items():
        prompt = "Here is a file:\n\n" + (HERE / file).read_text() + "\n\n" + task
        ms = tokens = steps = 0
        for seed in range(1, seeds + 1):
            t = ask(url, prompt, 1500, 1.0, seed)["timings"]
            ms += t["predicted_ms"]
            tokens += t["predicted_n"]
            steps += t["predicted_n"] - t["draft_n_accepted"]
        print(f"{label} {name:10s} {tokens / ms * 1e3:6.1f} t/s  tok/step {tokens / steps:5.2f}  ({tokens} tokens)",
              flush=True)


if __name__ == "__main__":
    main()
