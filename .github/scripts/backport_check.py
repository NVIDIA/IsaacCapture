#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that each commit a release PR adds is a faithful ``git cherry-pick -x`` of main.

Reads PR commits as git data only; nothing from the PR is executed. Local use:
``python3 .github/scripts/backport_check.py --base origin/release/1.8.x --head HEAD``.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import html
import os
import re
import subprocess
import sys

CHERRY_PICK_RE = re.compile(
    rb"^\(cherry picked from commit ([0-9a-f]{7,64})\)[ \t]*$", re.M
)
PR_SUFFIX_RE = re.compile(r"\s*(?:\(#\d+\)|\[\d+(?:\.\d+)*(?:\.x)?\])$")
RELEASE_PREFIX_RE = re.compile(r"^(?:\U0001f352\s*)?\[\d+(?:\.\d+)*(?:\.x)?\]\s*")
# Diff options shared by both sides of every comparison. -U0 drops context lines so
# a change still matches when the surrounding code differs between branches.
DIFF_OPTS = (
    "-p",
    "-U0",
    "-M",
    "--full-index",
    "--binary",
    "--no-color",
    "--no-ext-diff",
    "--no-textconv",
    "--diff-algorithm=histogram",
)
MAX_DETAIL_LINES = 20
MAX_HINTS = 3

OK, NEEDS_FIX, NEEDS_REVIEW = "ok", "fix", "review"


class GitError(RuntimeError):
    pass


def git(repo: str, *args: str, check: bool = True) -> bytes:
    proc = subprocess.run(
        ["git", "-C", repo, "-c", "core.quotePath=true", *args],
        capture_output=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise GitError(
            f"git {' '.join(args)}: {proc.stderr.decode(errors='replace').strip()}"
        )
    return proc.stdout


def resolve(repo: str, rev: str) -> str | None:
    out = git(
        repo, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}", check=False
    )
    return out.decode().strip() or None


def is_ancestor(repo: str, commit: str, ref: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", repo, "merge-base", "--is-ancestor", commit, ref],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


@dataclasses.dataclass
class FileChange:
    header: str
    meta: list[bytes]
    body: list[bytes]

    def same_as(self, other: FileChange) -> bool:
        return self.meta == other.meta and self.body == other.body


def parse_diff(raw: bytes) -> dict[str, FileChange]:
    """Map each file header to its mode/rename lines and its ordered +/- lines."""
    files: dict[str, FileChange] = {}
    cur: FileChange | None = None
    in_hunk = False
    for line in raw.split(b"\n"):
        if line.startswith(b"diff --git "):
            cur = FileChange(line.decode("utf-8", "replace"), [], [])
            files[cur.header] = cur
            in_hunk = False
        elif cur is None:
            continue
        elif line.startswith(b"@@"):
            in_hunk = True
        elif in_hunk and line[:1] in (b"+", b"-", b"\\"):
            cur.body.append(line)
        elif (
            not in_hunk
            and line
            and not line.startswith(
                (b"index ", b"similarity index", b"dissimilarity index")
            )
        ):
            cur.meta.append(line)
    return files


def commit_change(repo: str, commit: str) -> dict[str, FileChange]:
    parent = resolve(repo, f"{commit}^1")
    if parent is None:
        raise GitError(f"{commit} has no parent")
    return parse_diff(git(repo, "diff-tree", *DIFF_OPTS, parent, commit))


def combine(changes: list[dict[str, FileChange]]) -> dict[str, FileChange]:
    combined: dict[str, FileChange] = {}
    for change in changes:
        for header, fc in change.items():
            if header in combined:
                prev = combined[header]
                prev.body = prev.body + fc.body
                prev.meta = prev.meta + [m for m in fc.meta if m not in prev.meta]
            else:
                combined[header] = FileChange(fc.header, list(fc.meta), list(fc.body))
    return combined


@dataclasses.dataclass
class Diff:
    extra_files: list[str]
    missing_files: list[str]
    # header -> (lines only in the release commit, lines only in the source)
    changed_files: dict[str, tuple[list[bytes], list[bytes]]]

    @property
    def identical(self) -> bool:
        return not (self.extra_files or self.missing_files or self.changed_files)


def compare(release: dict[str, FileChange], source: dict[str, FileChange]) -> Diff:
    changed = {}
    for header, fc in release.items():
        src = source.get(header)
        if src is not None and not fc.same_as(src):
            extra = collections.Counter(fc.meta + fc.body) - collections.Counter(
                src.meta + src.body
            )
            missing = collections.Counter(src.meta + src.body) - collections.Counter(
                fc.meta + fc.body
            )
            changed[header] = (list(extra.elements()), list(missing.elements()))
    return Diff(
        extra_files=[h for h in release if h not in source],
        missing_files=[h for h in source if h not in release],
        changed_files=changed,
    )


@dataclasses.dataclass
class Result:
    commit: str
    subject: str
    status: str
    code: str
    reason: str
    fix: str = ""
    sources: list[str] = dataclasses.field(default_factory=list)
    diff: Diff | None = None
    hints: list[str] = dataclasses.field(default_factory=list)


def subject_of(repo: str, commit: str) -> str:
    return (
        git(repo, "log", "-1", "--format=%s", commit).decode("utf-8", "replace").strip()
    )


def normalize_subject(subject: str) -> str:
    return PR_SUFFIX_RE.sub("", RELEASE_PREFIX_RE.sub("", subject)).strip()


class Checker:
    def __init__(self, repo: str, main: str, base: str, head: str):
        self.repo = repo
        self.main = main
        self.base = base
        self.head = head
        self._main_subjects: list[tuple[str, str]] | None = None

    def commits(self) -> list[str]:
        out = git(
            self.repo,
            "rev-list",
            "--reverse",
            "--topo-order",
            self.head,
            "--not",
            self.base,
        )
        return out.decode().split()

    def run(self) -> list[Result]:
        return [self.check(c) for c in self.commits()]

    def check(self, commit: str) -> Result:
        subject = subject_of(self.repo, commit)
        parents = git(self.repo, "log", "-1", "--format=%P", commit).decode().split()
        if len(parents) > 1:
            return self.check_merge(commit, subject, parents)
        if not parents:
            return Result(
                commit,
                subject,
                NEEDS_FIX,
                "ROOT_COMMIT",
                "The commit has no parent, so its changes cannot be compared with main.",
                "Rebuild the branch on top of the release branch.",
            )
        if is_ancestor(self.repo, commit, self.main):
            return Result(
                commit, subject, OK, "ON_MAIN", "The commit itself is on main."
            )

        message = git(self.repo, "log", "-1", "--format=%B", commit)
        refs = list(dict.fromkeys(m.decode() for m in CHERRY_PICK_RE.findall(message)))
        if not refs:
            return Result(
                commit,
                subject,
                NEEDS_FIX,
                "NO_SOURCE",
                "The message has no `(cherry picked from commit <sha>)` line.",
                "Merge the fix to main first, then recreate this commit with "
                "`git cherry-pick -x <main-commit-sha>`.",
                hints=self.hints(commit, subject),
            )

        on_main = []
        for ref in refs:
            sha = resolve(self.repo, ref)
            if sha and is_ancestor(self.repo, sha, self.main):
                on_main.append(sha)
        if not on_main:
            return Result(
                commit,
                subject,
                NEEDS_FIX,
                "SOURCE_NOT_ON_MAIN",
                "No referenced source commit is reachable from main.",
                "If the original PR is not merged yet, merge it to main first, then re-run this check. "
                "If it was squash-merged, cherry-pick the squash commit that landed on main "
                "(`git cherry-pick -x <squash-sha>`), not a commit from the PR branch.",
                sources=refs,
                hints=self.hints(commit, subject),
            )

        diff = compare(
            commit_change(self.repo, commit),
            combine([commit_change(self.repo, s) for s in on_main]),
        )
        if diff.identical:
            return Result(
                commit,
                subject,
                OK,
                "CHERRY_PICK",
                "Changes match the source on main.",
                sources=on_main,
            )
        if diff.extra_files:
            return Result(
                commit,
                subject,
                NEEDS_FIX,
                "EXTRA_CHANGES",
                "The commit changes files that the source commit does not touch.",
                "Drop the unrelated changes from this commit. If they are needed, merge them to main "
                "first and cherry-pick them as their own commit.",
                sources=on_main,
                diff=diff,
            )
        return Result(
            commit,
            subject,
            NEEDS_REVIEW,
            "CHANGES_DIFFER",
            "The changes differ from the source on main, for example after resolving a conflict.",
            "If a clean `git cherry-pick -x` works, use it. If the release branch needed this "
            "adaptation, a maintainer must review the lines listed below; this check stays "
            "failed until the commit matches the source.",
            sources=on_main,
            diff=diff,
        )

    def check_merge(self, commit: str, subject: str, parents: list[str]) -> Result:
        if len(parents) != 2:
            return Result(
                commit,
                subject,
                NEEDS_FIX,
                "OCTOPUS_MERGE",
                "Merges of more than two parents cannot be verified.",
                "Rebase the branch onto the release branch and cherry-pick each commit from main.",
            )
        proc = subprocess.run(
            [
                "git",
                "-C",
                self.repo,
                "merge-tree",
                "--write-tree",
                "--no-messages",
                *parents,
            ],
            capture_output=True,
            check=False,
        )
        merged = proc.stdout.decode().split("\n", 1)[0].strip()
        tree = git(self.repo, "rev-parse", f"{commit}^{{tree}}").decode().strip()
        if proc.returncode == 0 and merged == tree:
            return Result(
                commit,
                subject,
                OK,
                "CLEAN_MERGE",
                "A conflict-free merge with no changes of its own.",
            )
        return Result(
            commit,
            subject,
            NEEDS_REVIEW,
            "MERGE_CHANGES",
            "The merge commit carries its own changes or conflict resolutions, which no main commit vouches for.",
            "Rebase onto the release branch instead of merging (`git rebase origin/<release-branch>`), "
            "so every change sits in a cherry-picked commit.",
        )

    def main_subjects(self) -> list[tuple[str, str]]:
        if self._main_subjects is None:
            fork_point = (
                git(self.repo, "merge-base", self.main, self.base, check=False)
                .decode()
                .strip()
            )
            span = f"{fork_point}..{self.main}" if fork_point else self.main
            out = git(
                self.repo, "log", "--no-merges", "-n", "5000", "--format=%H%x00%s", span
            )
            self._main_subjects = [
                tuple(line.split("\x00", 1))
                for line in out.decode("utf-8", "replace").splitlines()
                if "\x00" in line
            ]
        return self._main_subjects

    def hints(self, commit: str, subject: str) -> list[str]:
        """Main commits with the same subject: likely the squash commit to cherry-pick."""
        wanted = normalize_subject(subject)
        if not wanted:
            return []
        candidates = [
            sha for sha, s in self.main_subjects() if normalize_subject(s) == wanted
        ][:MAX_HINTS]
        if not candidates:
            return []
        release = commit_change(self.repo, commit)
        hints = []
        for sha in candidates:
            same = compare(release, commit_change(self.repo, sha)).identical
            hints.append(
                f"`{sha}` on main has the same subject; "
                + ("its changes match." if same else "its changes differ.")
            )
        return hints


# ---------------------------------------------------------------------------- report


def md_text(text: str) -> str:
    return html.escape(text, quote=True).replace("|", "&#124;").replace("`", "&#96;")


def pre_block(lines: list[bytes]) -> str:
    shown = [ln.decode("utf-8", "replace") for ln in lines[:MAX_DETAIL_LINES]]
    if len(lines) > MAX_DETAIL_LINES:
        shown.append(f"... {len(lines) - MAX_DETAIL_LINES} more line(s)")
    return "<pre>" + html.escape("\n".join(shown)) + "</pre>"


def render_diff(diff: Diff) -> list[str]:
    out = []
    for header in diff.extra_files:
        out.append(f"- Not in the source: <code>{md_text(header)}</code>")
    for header in diff.missing_files:
        out.append(
            f"- In the source but not in this commit: <code>{md_text(header)}</code>"
        )
    for header, (extra, missing) in diff.changed_files.items():
        out.append(f"- Different changes in <code>{md_text(header)}</code>")
        if extra:
            out.append(
                f"  <details><summary>Only in this commit ({len(extra)})</summary>{pre_block(extra)}</details>"
            )
        if missing:
            out.append(
                f"  <details><summary>Only in the source ({len(missing)})</summary>{pre_block(missing)}</details>"
            )
        if not extra and not missing:
            out.append("  Same lines, in a different order.")
    return out


STATUS_LABEL = {
    OK: "Pass",
    NEEDS_FIX: "Fail",
    NEEDS_REVIEW: "Fail: needs maintainer review",
}


def render(results: list[Result], base: str) -> str:
    failed = [r for r in results if r.status != OK]
    lines = ["## Backport from main", ""]
    if not results:
        lines.append(f"This pull request adds no commits to `{md_text(base)}`.")
        return "\n".join(lines) + "\n"
    if failed:
        lines.append(
            f"**{len(failed)} of {len(results)} commit(s) are not verified cherry-picks from main.** "
            "Every commit in a release pull request must be `git cherry-pick -x` of a commit already "
            "on main, with the same changes."
        )
    else:
        lines.append(f"All {len(results)} commit(s) are verified against main.")
    lines += [
        "",
        "| Release commit | Subject | Source on main | Result |",
        "|---|---|---|---|",
    ]
    for r in results:
        sources = "<br>".join(f"`{s}`" for s in r.sources) or "none"
        lines.append(
            f"| `{r.commit[:12]}` | {md_text(r.subject)} | {sources} | {STATUS_LABEL[r.status]} (`{r.code}`) |"
        )
    for r in failed:
        lines += ["", f"### `{r.commit}`: {STATUS_LABEL[r.status]}", ""]
        lines.append(f"- Subject: {md_text(r.subject)}")
        lines.append(
            "- Referenced source: " + (", ".join(f"`{s}`" for s in r.sources) or "none")
        )
        lines.append(f"- Reason (`{r.code}`): {r.reason}")
        lines.append(f"- Fix: {r.fix}")
        lines += [f"- Hint: {h}" for h in r.hints]
        if r.diff is not None:
            lines += render_diff(r.diff)
    if failed:
        lines += [
            "",
            "After fixing, push to this pull request and the check runs again. If only main changed "
            "(the source has now merged), a maintainer can re-run this job, or the author can close "
            "and reopen the pull request.",
        ]
    return "\n".join(lines) + "\n"


def annotate(results: list[Result]) -> None:
    # Only hex SHAs and fixed text reach stdout, so commit content cannot inject workflow commands.
    for r in results:
        if r.status == OK:
            continue
        src = ",".join(s[:12] for s in r.sources) or "none"
        kind = "needs maintainer review" if r.status == NEEDS_REVIEW else "fails"
        print(
            f"::error title=Backport from main::Commit {r.commit[:12]} {kind} ({r.code}); source: {src}."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=".")
    parser.add_argument(
        "--main", default="origin/main", help="ref of the official main branch"
    )
    parser.add_argument(
        "--base", required=True, help="ref of the release branch the PR targets"
    )
    parser.add_argument("--head", required=True, help="PR head commit")
    args = parser.parse_args(argv)

    for name in ("main", "base", "head"):
        if resolve(args.repo, getattr(args, name)) is None:
            print(f"::error title=Backport from main::Cannot resolve --{name}.")
            return 2
    results = Checker(args.repo, args.main, args.base, args.head).run()
    report = render(results, args.base)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(report)
        annotate(results)
    else:
        sys.stdout.write(report)
    return 1 if any(r.status != OK for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
