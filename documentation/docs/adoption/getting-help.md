# Getting help

obuka is MIT-licensed and developed in the open. The default support
model is GitHub issues. There is also a paid consulting offer for
scope where free-tier help isn't a good fit.

## Free tier — GitHub issues

For bugs, feature requests, integration questions, and general "is this
the right tool?" — open an issue at
[github.com/skelf-labs/obuka/issues](https://github.com/skelf-labs/obuka/issues).

The bug-report form (`.github/ISSUE_TEMPLATE/bug_report.yml`) asks
for the right shape of context up-front:

- `obuka` commit / tag (`git rev-parse HEAD`)
- The `feature_status` JSON from the runner if it's a feature-not-engaging
  question
- Coordinator + agent logs if it's a control-plane question
- The `nvidia-smi` output + image + PyTorch version for compatibility
  questions

For broader design or scoping discussions, open an issue with the
`question` label.

### What turn-around looks like

Best-effort, single maintainer. Reproducible bugs with the right
context usually get a response within a week; vaguer questions can take
longer.

## Security issues

[`SECURITY.md`](https://github.com/skelf-labs/obuka/blob/main/SECURITY.md)
has the disclosure process. **Do not** open public issues for
vulnerabilities. Report them through
[GitHub private vulnerability reporting](https://github.com/skelf-labs/obuka/security/advisories/new).
Acknowledgement within 72 hours, status within 7 days, fix within 30 days for high-severity issues.

## Paid consulting

Available for scopes where free-tier help isn't a fit — the things
listed below come up often enough to package, and each costs more in
unstructured GitHub-issue back-and-forth than it would in a focused
engagement.

### Concrete scopes the team will engage on

**Multi-node fabric setup.** obuka's coordinator + agent design supports
multi-node, but our measurements top out at a single rented box; we
have not exercised it against InfiniBand / RoCE fabric at scale. If
you're trying to run obuka across an HGX-class cluster, an engagement
typically covers: NCCL env tuning per fabric, multi-rail or
NIC-affinity, replan latency budgeting, and topology-discovery edge
cases that aren't covered in our tests.

**Planner profile tuning for your model + cluster.** The Rust
`JointPlanner` (in `crates/coordinator/src/planner/joint.rs`) currently
uses a default 1.3B GPT model profile. For workloads that differ
significantly (vision transformers, mixture-of-experts, retrieval-augmented
training), the bucket-vs-collective tradeoff curve looks different and
the joint planner needs a tuned `ModelProfile`. An engagement here
delivers: a model profile fitted to your workload, validated against
real-hardware step times, and a runbook for when to re-fit.

**Sustained-load benchmarking.** Multi-day pilots on dedicated
hardware to measure obuka under the spot-preemption / topology-churn
conditions that real production has and we have not exercised. Includes:
replan-latency measurement, plan-distribution fan-out testing,
coordinator-failover impact on in-flight runs.

**Migration from DeepSpeed or Megatron.** If you're on DeepSpeed today
and want to see whether obuka would let you drop down to plain PyTorch
DDP with comparable performance, an engagement covers: a like-for-like
comparison on your workload, a migration plan if the numbers check out,
and an honest "don't bother" recommendation if they don't.

**Pilot for the continuous-fine-tuning use case.** This is one of the
three use cases on the [Where it fits](where-it-fits.md) page that we
have not directly measured. Concrete pilot scope: 4-week deployment
with weekly check-ins, success criteria up front, sized for your
cluster.

### What we will not do at any price

- Build a managed / hosted obuka. The product is a binary you run; if
  you want a managed service, use a different tool.
- Build framework-specific integrations beyond PyTorch DDP/FSDP.
- Take on indefinite SLA-style support contracts. Engagements are
  scope-bounded and time-bounded.

### Contact

Open an issue titled `Consulting: <scope>` with the `question` label, or
contact [Skelf Labs](https://github.com/skelf-labs) on GitHub. Keep anything
confidential out of the issue; we will move to a private channel. Lead with the scope you have in mind (one of the four above is best),
a one-paragraph description of your cluster + workload, and a
preferred timeline. Replies within 3 business days.

## Where this is *not* heading

To be explicit: there is no enterprise tier, no hosted product, and no
license-fee version of obuka in the roadmap. The OSS project is the
product; consulting is for problems the OSS docs can't compress into a
README.
