"""Turn a pytest JUnit XML report into a short Markdown summary (shown on the GitHub run page)."""

import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path


def main(path):
    report = Path(path)
    if not report.exists():
        print("### Lab 10 tests\n\nNo test report was produced (the test step did not run).")
        return
    root = ElementTree.parse(report).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    tests, failures = int(suite.get("tests", 0)), int(suite.get("failures", 0))
    errors, skipped = int(suite.get("errors", 0)), int(suite.get("skipped", 0))
    passed = tests - failures - errors - skipped
    status = "PASSED" if failures == 0 and errors == 0 else "FAILED"
    print(f"### Lab 10 tests: {status}\n")
    print("| tests | passed | failed | errors | skipped | time (s) |\n|---|---|---|---|---|---|")
    print(f"| {tests} | {passed} | {failures} | {errors} | {skipped} | {float(suite.get('time', 0)):.1f} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test-results.xml")
