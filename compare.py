import argparse
import json
from pathlib import Path
from common import compare_rows


def main():
    parser = argparse.ArgumentParser(description="Compare continuation tokens and run settings; nonzero exit on mismatch.")
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--output")
    args = parser.parse_args()
    def read(path):
        return [json.loads(line) for line in Path(path).read_text().split("\n") if line.strip()]
    result = compare_rows(read(args.baseline), read(args.candidate))
    text = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(text)
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
