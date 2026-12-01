# Publish this repository to GitHub (preserve commit history)

**You cannot upload the ZIP itself through the GitHub web file uploader and expect its Git commit history to appear.** The ZIP includes a `.git/` directory. Extract the ZIP onto your own computer and push the *Git repository*, not the ZIP file, to a fresh empty GitHub repository.

The dates in this archive are a **synthetic/reconstructed timeline**, not evidence that the original development or experiments occurred on those dates. Never describe the reconstructed activity as verified historical contributions.

## 1. Unzip, check the history and set your author identity

In a terminal inside the extracted `cache-rl-replacement-study` folder:

```bash
git status
git log --date=short --format='%h %ad %an <%ae> %s'
```

The included commits currently have the placeholder `Archive Import <archive@example.invalid>` author. GitHub will **not** associate that placeholder with your account. If you are the authorized author of the original work and want attribution to your account, use a verified GitHub email or your own GitHub `noreply` email to rewrite the archival commit attribution **before the first push**:

```bash
python tools/set_github_author.py --name "Your Name" --email "your-verified-email@example.com"
```

This script rewrites *all* archived author and committer identities (and hence changes commit SHAs) while retaining the existing dates and file contents. Run it only for work that you are entitled to attribute to yourself. Review the resulting `git log` output. To leave archival attribution unchanged, skip this step.

GitHub contributions require the author email to belong to your GitHub account, the commits to be reachable from the repository's default branch, and other [GitHub contribution criteria](https://docs.github.com/en/account-and-profile/reference/profile-contributions-reference). GitHub displays dates according to UTC. **Profile contribution visibility is not guaranteed.**

## 2. Create a new empty repository on GitHub

Create a fresh repository at https://github.com/new, e.g. `adaptive-cache-rl`. **Do not initialize it with a new README, `.gitignore`, or license**; those files are already present.

## 3. Push all existing commits

```bash
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/adaptive-cache-rl.git
git push -u origin main
```

Replace `YOUR_USERNAME` and the repository name with your GitHub details. Authenticate using the method GitHub provides (GitHub CLI, credential manager, or SSH). If `origin` is already defined, replace or update it rather than creating a duplicate remote.

## 4. Verify the result

On GitHub, select the repository's **History / Commits** view on the `main` branch and verify the schedule. The [commit-history document](COMMIT_HISTORY.md) records every dated commit. Ensure your profile email settings match the email you used if you expect GitHub to associate any contributions. GitHub may need time to show them.

## What is included / what is not

- The ZIP includes the **full local `.git/` history** and the repository's full working tree.
- `Results/` contains selected plots and CSVs; `training_500k/` includes the complete source/results export.
- `docs/original_reports/` contains the supplied PDFs, DOCX, and PPTX. The supplied final report itself is marked December 2, 2026, despite this reconstructed timeline ending December 1. That discrepancy is specifically disclosed.
- The notebook referred to by the source README was not in the provided archive.
- Nothing has been pushed to your account by this package; no live GitHub graph is asserted.
