sample_issue.json - the input used by run.bat (single-issue mode).

It is row 1128 of the official NLBSE'24 test file (data/raw/issues_test.csv), issue_id test-1128,
from bitcoin/bitcoin. Fields:
  issue_id  local identifier (split + source row number); only used for logging
  repo      repository; selects the fixed examples and restricts retrieval to the same project
  title     issue title   } the only two fields that are sent to the model
  body      issue body    }

The reference label (bug) is deliberately NOT in the input file. The system never sees it; you can
check it in data/processed/labels.csv.

To classify your own issue, copy this file, edit title/body/repo and run:
    run.bat path\to\your_issue.json
repo should be one of: bitcoin/bitcoin, facebook/react, microsoft/vscode, opencv/opencv,
tensorflow/tensorflow. For any other value, fixed_3shot is skipped and retrieval searches all
five projects.
