"""Speed test with long prompts, cut from a text file.

long.py <url> <label> <text file> [prompt lengths in characters]
"""
import sys

from client import ask


def main():
    url, label = sys.argv[1], sys.argv[2]
    text = open(sys.argv[3]).read()
    lengths = [int(c) for c in (sys.argv[4] if len(sys.argv) > 4 else "12000,60000").split(",")]
    for length in lengths:
        prompt = text[:length] + "\n\nSummarise the text above in ten bullet points."
        t = ask(url, prompt, 300, 1.0, 42)["timings"]
        print(f"{label} prompt {t['prompt_n']:6d} tok {t['prompt_ms']:7.0f} ms {t['prompt_per_second']:6.0f} t/s | "
              f"{t['predicted_n']} tok {t['predicted_per_second']:6.1f} t/s", flush=True)


if __name__ == "__main__":
    main()
