# Security Policy

## Scope & Guarantees

`brierbook` is a pure-Rust aggregation and scoring library:
- `#![forbid(unsafe_code)]` enforced in `crates/brierbook`.
- Zero network calls, zero subprocesses, and strict validation against `NaN`, `Inf`, non-simplex peer predictions, and double-settled markets.

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please report security or soundness issues privately via GitHub Security Advisories on [`david-engelmann/brierbook`](https://github.com/david-engelmann/brierbook/security/advisories).
