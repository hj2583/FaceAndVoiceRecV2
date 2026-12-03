# SBOM and dependency audit summary

Generated: 2026-11-13

## Scope

Python manifests found: `pyproject.toml`, `requirements.txt`, and `requirements-gpu.txt`. No dependency lockfile or manifests for other ecosystems were found. The SBOM describes packages reachable from declared direct dependencies in the local `venv`; GPU requirements are included as declarations in `dependencies.md`, but the environment was not resolved separately against that profile.

## Counts

- Python resolved components: 144
- pip-audit matches: 71 across 5 packages; 67 distinct advisories after merging aliases
- Vulnerable packages: filelock (17), pillow (42), soupsieve (1), sqlitedict (1), transformers (6)
- Direct declarations absent from the environment: 4 (`nvidia-cublas`, `nvidia-cuda-runtime`, `nvidia-cudnn-cu13`, `onnxruntime-gpu`)

## Top risks / follow-up

- Highest severity findings are listed first in `vulnerabilities.md`; several direct packages have available major-version fixes. Review compatibility before upgrading.
- Vulnerability scan ran against the installed virtual environment, which may include packages beyond production runtime scope.
- No lockfile was present, so transitive dependencies reflect the current environment and are not a reproducible resolver result.
- `requirements.txt` and `requirements-gpu.txt` are alternative profiles; GPU dependencies were not installed in the current environment.

## Tools used

- `pip list --format=json`, `pip list --outdated --format=json`, `pip check` (`No broken requirements found`), and `pip-audit 2.10.1` (71 matches; exit code 1 because findings were reported).
- OSV advisory metadata and GitHub advisory severity labels were used to enrich the pip-audit findings.
- Installed distribution metadata, PEP 508 requirements, and project manifests were used to construct the dependency graph and identify top-level parents.

## Tools unavailable / limitations

- `pipdeptree` is not installed; graph reconstructed from installed package metadata.
- No lockfile; some licenses are not published in metadata and are marked `Unknown`.
- CVSS v4 numeric scores were unavailable for some advisories; those rows show the published severity label with score unavailability.
