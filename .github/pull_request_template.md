## What changes

<!-- one or two sentences -->

## Validation

- [ ] `pytest src/bhaskera/tests src/bhaskera/inference/tests -q`
- [ ] `ruff check --select F src/`
- [ ] GPU run (config, GPU model, log excerpt) — if training, export or serving behaviour changes

## Checklist

- [ ] No model names in code paths (structural detection or verified candidates instead)
- [ ] No machine-specific paths, hosts or cluster settings
- [ ] Docs / example configs updated if public behaviour changed
- [ ] `CHANGELOG.md` entry
