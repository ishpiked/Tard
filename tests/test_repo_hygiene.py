import unittest
from pathlib import Path


class RepoHygieneTests(unittest.TestCase):
    def test_wrangler_state_is_ignored_and_not_tracked(self):
        repo_root = Path(__file__).resolve().parents[1]
        gitignore = (repo_root / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".wrangler/", gitignore)

        # Representative Wrangler artifacts must be ignored by git.
        ignored = __import__("subprocess").run(
            ["git", "check-ignore", ".wrangler/state/v3/example.sqlite", ".wrangler/tmp/dev/worker.js"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ignored.returncode, 0, ignored.stdout + ignored.stderr)

        tracked = __import__("subprocess").run(
            ["git", "ls-files", ".wrangler"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(tracked.returncode, 0, tracked.stderr)
        self.assertEqual(tracked.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()