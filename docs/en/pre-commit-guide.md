# Pre-commit Code Check Configuration

This document describes the pre-commit code check configuration for the catccos project.

## Newly Added Check List

### 1. General Basic Checks ([pre-commit-hooks](https://github.com/pre-commit/pre-commit-hooks))

| Hook | Function |
|------|------|
| `trailing-whitespace` | Removes trailing spaces at line ends |
| `end-of-file-fixer` | Ensures files end with a newline |
| `check-yaml` | Validates YAML syntax |
| `check-json` | Validates JSON syntax |
| `check-added-large-files` | Prevents committing large files (default >500KB)|
| `check-merge-conflict` | Detects merge conflict markers |
| `detect-private-key` | Detects private key/sensitive information leaks |

### 2. Python Code Check ([ruff](https://github.com/astral-sh/ruff))

- **ruff lint**: Code convention check (rule configuration in `pre-commit/pyproject.toml`)
  - Enables `D209` (multi-line docstring format)
  - Enables `SIM115` (recommends `with` statements)
- **ruff format**: Automatic code formatting
- **Configuration**: Uses `pre-commit/pyproject.toml`, compatible with Python 3.10+

### 3. Python Security Scanning ([bandit](https://github.com/PyCQA/bandit))

- Scans common Python security vulnerabilities (such as hardcoded passwords, unsafe eval, and SQL injection)
- **Configuration**: Medium severity and above; configuration in `pre-commit/pyproject.toml`

### 4. Spell Check ([typos](https://github.com/crate-ci/typos))

- Detects spelling errors in code and documentation
- **Configuration**: `pre-commit/typos.toml`, with an allowlist of Ascend ecosystem terms added

### 5. C++ Code Formatting ([clang-format](https://clang.llvm.org/docs/ClangFormat.html))

- Automatically formats C/C++ code
- **Style**: Google Style, 4-space indentation, 120-column limit, Allman brace style
- **Matched files**: `*.c, *.h, *.cpp, *.hpp, *.cc, *.hh, *.cxx, *.hxx`

## Configuration File Description

| File | Purpose |
|------|------|
| `.pre-commit-config.yaml` | Main pre-commit configuration that defines hooks |
| `pre-commit/pyproject.toml` | Python tool configuration (ruff, bandit)|
| `pre-commit/typos.toml` | Spell check dictionary allowlist |

## Usage

```bash
# Install the hooks (first time)
pre-commit install

# Run checks on all files
pre-commit run --all-files

# Checks are triggered automatically on commit
git commit -m "..."
```
