# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the backport checker against throwaway git repositories."""

import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from repo_paths import repo_root

spec = importlib.util.spec_from_file_location(
    "backport_check", repo_root() / ".github/scripts/backport_check.py"
)
check = importlib.util.module_from_spec(spec)
sys.modules["backport_check"] = check
spec.loader.exec_module(check)

GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}
APP = [f"line {i}" for i in range(1, 31)]


class BackportCheckTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, GIT_ENV)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("GITHUB_STEP_SUMMARY", None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = tmp.name
        self.git("init", "-q", "-b", "main")
        self.write("app.py", APP)
        self.write("docs.md", ["# Docs"])
        self.commit("initial")
        self.git("branch", "release/1.0.x")
        # Release-only drift near the fix site: patch context differs, the change does not.
        self.git("checkout", "-q", "release/1.0.x")
        self.edit("app.py", 2, "line 2 (release)")
        self.commit("release-only tweak")
        self.git("checkout", "-q", "main")

    # ------------------------------------------------------------ helpers

    def git(self, *args):
        return subprocess.run(
            ["git", "-C", self.repo, *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    def write(self, name, lines):
        Path(self.repo, name).write_text("\n".join(lines) + "\n")

    def edit(self, name, lineno, text):
        lines = Path(self.repo, name).read_text().splitlines()
        lines[lineno - 1] = text
        self.write(name, lines)

    def commit(self, message):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def main_fix(self, subject="fix: correct line 5", lineno=5, text="line 5 fixed"):
        self.git("checkout", "-q", "main")
        self.edit("app.py", lineno, text)
        return self.commit(subject)

    def pr_branch(self, name="pr"):
        self.git("checkout", "-q", "-B", name, "release/1.0.x")

    def pick(self, sha):
        self.git("cherry-pick", "-x", sha)
        return self.git("rev-parse", "HEAD")

    def amend_with(self, edit_fn):
        edit_fn()
        self.git("add", "-A")
        self.git("commit", "-q", "--amend", "--no-edit")
        return self.git("rev-parse", "HEAD")

    def run_check(self, head="pr"):
        return check.Checker(self.repo, "main", "release/1.0.x", head).run()

    def run_main(self):
        with redirect_stdout(io.StringIO()):
            return check.main(
                [
                    "--repo",
                    self.repo,
                    "--main",
                    "main",
                    "--base",
                    "release/1.0.x",
                    "--head",
                    "pr",
                ]
            )

    def codes(self, results):
        return [r.code for r in results]

    # ------------------------------------------------------------ scenarios

    def test_clean_cherry_pick_passes_despite_context_drift(self):
        fix = self.main_fix()
        self.pr_branch()
        self.pick(fix)
        (result,) = self.run_check()
        self.assertEqual(result.code, "CHERRY_PICK")
        self.assertEqual(result.sources, [fix])

    def test_missing_source_fails(self):
        self.pr_branch()
        self.edit("app.py", 5, "line 5 fixed")
        self.commit("fix: correct line 5")
        (result,) = self.run_check()
        self.assertEqual((result.status, result.code), (check.NEEDS_FIX, "NO_SOURCE"))

    def test_source_not_yet_on_main_fails_with_squash_hint(self):
        self.git("checkout", "-q", "-b", "feature", "main")
        self.edit("app.py", 5, "line 5 fixed")
        branch_commit = self.commit("fix: correct line 5")
        self.pr_branch()
        self.pick(branch_commit)
        (result,) = self.run_check()
        self.assertEqual(
            (result.code, result.sources), ("SOURCE_NOT_ON_MAIN", [branch_commit])
        )
        self.assertEqual(result.hints, [])

        squash = self.main_fix(subject="fix: correct line 5 (#42)")
        (result,) = self.run_check()
        self.assertEqual(result.code, "SOURCE_NOT_ON_MAIN")
        self.assertEqual(
            result.hints,
            [f"`{squash}` on main has the same subject; its changes match."],
        )

    def test_unknown_source_sha_fails(self):
        self.pr_branch()
        self.edit("app.py", 5, "line 5 fixed")
        self.commit("fix\n\n(cherry picked from commit " + "f" * 40 + ")")
        (result,) = self.run_check()
        self.assertEqual(result.code, "SOURCE_NOT_ON_MAIN")

    def test_valid_sha_with_extra_file_fails(self):
        fix = self.main_fix()
        self.pr_branch()
        self.pick(fix)
        self.amend_with(lambda: self.write("docs.md", ["# Docs", "smuggled"]))
        (result,) = self.run_check()
        self.assertEqual(
            (result.status, result.code), (check.NEEDS_FIX, "EXTRA_CHANGES")
        )
        self.assertEqual(result.diff.extra_files, ["diff --git a/docs.md b/docs.md"])

    def test_valid_sha_with_extra_hunk_in_same_file_needs_review(self):
        fix = self.main_fix()
        self.pr_branch()
        self.pick(fix)
        self.amend_with(lambda: self.edit("app.py", 25, "line 25 smuggled"))
        (result,) = self.run_check()
        self.assertEqual(
            (result.status, result.code), (check.NEEDS_REVIEW, "CHANGES_DIFFER")
        )
        extra, missing = result.diff.changed_files["diff --git a/app.py b/app.py"]
        self.assertEqual(extra, [b"-line 25", b"+line 25 smuggled"])
        self.assertEqual(missing, [])

    def test_one_bad_commit_among_several_fails_the_pr(self):
        first = self.main_fix()
        second = self.main_fix(
            subject="fix: correct line 15", lineno=15, text="line 15 fixed"
        )
        self.pr_branch()
        self.pick(first)
        self.edit("app.py", 20, "line 20 unreviewed")
        self.commit("tweak line 20")
        self.pick(second)
        results = self.run_check()
        self.assertEqual(
            self.codes(results), ["CHERRY_PICK", "NO_SOURCE", "CHERRY_PICK"]
        )
        self.assertEqual(self.run_main(), 1)

    def test_conflict_resolution_that_changes_the_patch_needs_review(self):
        self.git("checkout", "-q", "release/1.0.x")
        self.edit("app.py", 10, "line 10 release")
        self.commit("release-only change to line 10")
        fix = self.main_fix(lineno=10, text="line 10 fixed")
        self.pr_branch()
        conflict = subprocess.run(
            ["git", "-C", self.repo, "cherry-pick", "-x", fix],
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(conflict.returncode, 0)
        resolved = list(APP)
        resolved[1] = "line 2 (release)"
        resolved[9] = "line 10 fixed"
        self.write("app.py", resolved)
        self.git("add", "-A")
        self.git("-c", "core.editor=true", "cherry-pick", "--continue")
        (result,) = self.run_check()
        self.assertEqual(
            (result.status, result.code), (check.NEEDS_REVIEW, "CHANGES_DIFFER")
        )
        extra, missing = result.diff.changed_files["diff --git a/app.py b/app.py"]
        self.assertEqual((extra, missing), ([b"-line 10 release"], [b"-line 10"]))

    def test_same_pr_goes_from_fail_to_pass_after_new_push(self):
        self.git("checkout", "-q", "-b", "feature", "main")
        self.edit("app.py", 5, "line 5 fixed")
        branch_commit = self.commit("fix: correct line 5")
        self.pr_branch()
        self.pick(branch_commit)
        self.assertEqual(self.codes(self.run_check()), ["SOURCE_NOT_ON_MAIN"])
        # The fix squash-merges to main; the author re-picks the squash commit on the same branch.
        squash = self.main_fix(subject="fix: correct line 5 (#42)")
        self.git("checkout", "-q", "pr")
        self.git("reset", "-q", "--hard", "release/1.0.x")
        self.pick(squash)
        self.assertEqual(self.codes(self.run_check()), ["CHERRY_PICK"])

    def test_rerun_passes_once_main_contains_the_source(self):
        self.git("checkout", "-q", "-b", "feature", "main")
        self.edit("app.py", 5, "line 5 fixed")
        source = self.commit("fix: correct line 5")
        self.pr_branch()
        head = self.pick(source)
        self.assertEqual(self.codes(self.run_check(head)), ["SOURCE_NOT_ON_MAIN"])
        self.git("checkout", "-q", "main")
        self.git("merge", "-q", "--ff-only", "feature")
        self.assertEqual(self.codes(self.run_check(head)), ["CHERRY_PICK"])

    def test_clean_update_branch_merge_passes(self):
        fix = self.main_fix()
        self.pr_branch()
        self.pick(fix)
        self.git("checkout", "-q", "release/1.0.x")
        self.write("notes.md", ["release note"])
        self.commit("release moved on")
        self.git("checkout", "-q", "pr")
        self.git("merge", "-q", "--no-edit", "release/1.0.x")
        self.assertEqual(self.codes(self.run_check()), ["CHERRY_PICK", "CLEAN_MERGE"])

    def test_merge_with_own_changes_needs_review(self):
        fix = self.main_fix()
        self.pr_branch()
        self.pick(fix)
        self.git("checkout", "-q", "release/1.0.x")
        self.write("notes.md", ["release note"])
        self.commit("release moved on")
        self.git("checkout", "-q", "pr")
        self.git("merge", "-q", "--no-commit", "release/1.0.x")
        self.write("docs.md", ["# Docs", "hidden in the merge"])
        self.git("add", "-A")
        self.git("commit", "-q", "--no-edit")
        results = self.run_check()
        self.assertEqual(self.codes(results), ["CHERRY_PICK", "MERGE_CHANGES"])
        self.assertEqual(results[1].status, check.NEEDS_REVIEW)

    def test_chained_cherry_pick_uses_the_main_source(self):
        self.git("checkout", "-q", "-b", "release/2.0.x", "main")
        self.write("other.md", ["2.0 only"])
        self.commit("2.0 only")
        fix = self.main_fix()
        self.git("checkout", "-q", "-b", "pick-2.0", "release/2.0.x")
        mid = self.pick(fix)
        self.pr_branch()
        self.pick(mid)
        (result,) = self.run_check()
        self.assertEqual((result.code, result.sources), ("CHERRY_PICK", [fix]))

    def test_reordered_lines_are_not_a_match(self):
        fix = self.main_fix(subject="fix: add two lines", lineno=6, text="line 6\nb\nc")
        self.pr_branch()
        self.edit("app.py", 6, "line 6\nc\nb")
        self.commit(f"fix: add two lines\n\n(cherry picked from commit {fix})")
        (result,) = self.run_check()
        self.assertEqual(result.code, "CHANGES_DIFFER")

    def test_commit_already_on_main_passes(self):
        self.main_fix()
        self.git("checkout", "-q", "-B", "pr", "main")
        results = self.run_check()
        self.assertTrue(results)
        self.assertTrue(all(r.code == "ON_MAIN" for r in results), self.codes(results))

    def test_report_and_annotations_escape_commit_content(self):
        self.pr_branch()
        self.edit("app.py", 5, "line 5 fixed")
        self.commit("::warning::x | <img src=x> `code`")
        summary = Path(self.repo, "summary.md")
        os.environ["GITHUB_STEP_SUMMARY"] = str(summary)
        out = io.StringIO()
        with redirect_stdout(out):
            rc = check.main(
                [
                    "--repo",
                    self.repo,
                    "--main",
                    "main",
                    "--base",
                    "release/1.0.x",
                    "--head",
                    "pr",
                ]
            )
        self.assertEqual(rc, 1)
        report = summary.read_text()
        self.assertIn("::warning::x &#124; &lt;img src=x&gt; &#96;code&#96;", report)
        self.assertNotIn("<img", report)
        for line in out.getvalue().splitlines():
            self.assertTrue(
                line.startswith("::error title=Backport from main::Commit "), line
            )
            self.assertNotIn("img", line)

    def test_pr_without_commits_passes(self):
        self.pr_branch()
        self.assertEqual(self.run_check(), [])
        self.assertEqual(self.run_main(), 0)


if __name__ == "__main__":
    unittest.main()
