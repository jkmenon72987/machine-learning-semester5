"""
Lab 10 - Task 5: intentional CI failure for the "deliberately failing run".

Executed by the workflow ONLY when it is started manually with
simulate_failure = true. The normal tests have already run (and passed) when
this step starts; it then exits with code 1 so the run is marked as failed,
and prints why. It is not a test and is never part of a push-triggered run.
"""

import sys

MESSAGE = ("INTENTIONAL FAILURE: this step was deliberately triggered for the Lab 10 CI demonstration "
           "(workflow_dispatch input simulate_failure = true). The pytest suite itself ran normally in the "
           "previous step. Re-run the workflow with simulate_failure = false to get a normal, passing run.")


def main():
    # '::error' is GitHub's workflow command for an annotation shown on the run summary page.
    print(f"::error title=Lab 10 CI failure demonstration::{MESSAGE}")
    print(MESSAGE, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
