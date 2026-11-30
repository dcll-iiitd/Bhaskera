# Security policy

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Report them privately through GitHub: on the repository page, open the **Security** tab and choose **Report a vulnerability** ([GitHub's guide](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)). Include what is affected, how to reproduce it, and the impact you expect.

We will acknowledge the report, keep you informed while we investigate, and credit you in the advisory unless you prefer otherwise.

## Supported versions

Security fixes go into the latest release (currently 3.0.x).

## Things to know when running Bhaskera

- `model.trust_remote_code: true` executes Python code shipped with a model repository. Only enable it for models whose code you trust, and pin a revision.
- Checkpoints, tokenised caches and exported models are loaded from the paths in your config; keep them on storage only trusted users can write to.
- The Ray Dashboard (`monitoring.dashboard: true`) and the metrics port listen on all interfaces by default (`dashboard_host: 0.0.0.0`); restrict them with `dashboard_host: 127.0.0.1` or firewall rules on shared networks.
