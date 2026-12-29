import re
import subprocess
import unittest
from pathlib import Path


class RepoHygieneTests(unittest.TestCase):
    def test_credentials_stay_out_of_source_and_templates(self):
        root = Path(__file__).resolve().parents[1]
        files = subprocess.check_output(["git", "ls-files", "-z"], cwd=root, text=True).split("\0")
        secrets = re.compile(
            rb"(?:nvapi-|gsk_|sk-|gh[pousr]_)[\w-]{24,}|AIza[\w-]{32,}|AKIA[A-Z0-9]{16}|"
            rb"\b\d{6,}:[A-Za-z0-9_-]{30,}|-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"
        )
        for name in files:
            path = root / name
            if not path.is_file():
                continue
            if path.name.startswith((".env", ".dev.vars")) and not name.endswith(".example"):
                self.fail(f"Tracked environment file in {name}")
            # Never include a possible secret in assertion output.
            if secrets.search(path.read_bytes()):
                self.fail(f"Possible credential in {name}")
        for line in (root / ".env.example").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if re.search(r"(?:TOKEN|API_KEY(?:_\d+)?|SECRET|CLIENT_ID|OWNER_ID)$", key.strip()) and value.strip():
                self.fail("Environment template contains a credential or account ID")

    def test_wrangler_state_is_ignored_and_not_tracked(self):
        repo_root = Path(__file__).resolve().parents[1]
        gitignore = (repo_root / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".wrangler/", gitignore)

        # Representative Wrangler artifacts must be ignored by git.
        ignored = subprocess.run(
            ["git", "check-ignore", ".wrangler/state/v3/example.sqlite", ".wrangler/tmp/dev/worker.js"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ignored.returncode, 0, ignored.stdout + ignored.stderr)

        tracked = subprocess.run(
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
