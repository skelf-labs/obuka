# Contributing

How to contribute to the GPU-Aware Training Stack.

## Getting Started

1. **Read the docs**: Start with [Overview](../getting-started/overview.md) and [Architecture](architecture.md)
2. **Set up environment**: Follow [Installation](../getting-started/installation.md)
3. **Run tests**: Ensure `cargo test` passes
4. **Find an issue**: Check GitHub issues for good first issues

## Development Workflow

### 1. Fork and Clone

```bash
git clone https://github.com/YOUR-USERNAME/obuka.git
cd obuka
git remote add upstream https://github.com/skelf-labs/obuka.git
```

### 2. Create Branch

```bash
git checkout -b feature/my-feature
# or
git checkout -b fix/bug-description
```

### 3. Make Changes

Follow the coding standards below.

### 4. Test

```bash
# Run all tests
cargo test

# Run clippy
cargo clippy -- -D warnings

# Format code
cargo fmt
```

### 5. Commit

```bash
git add .
git commit -m "feat: add new feature"
```

Follow [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` new feature
- `fix:` bug fix
- `docs:` documentation
- `test:` adding tests
- `refactor:` code refactoring
- `chore:` maintenance

### 6. Push and PR

```bash
git push origin feature/my-feature
```

Open a Pull Request on GitHub.

## Coding Standards

### Rust

```rust
// Use rustfmt defaults
cargo fmt

// Pass clippy with no warnings
cargo clippy -- -D warnings

// Document public APIs
/// Generates a TAC plan for the given topology.
///
/// # Arguments
/// * `topology` - The cluster topology snapshot
///
/// # Returns
/// A TAC plan optimized for the topology
pub fn generate_plan(topology: &TopologySnapshot) -> Result<TacPlan, Error> {
    // ...
}
```

### Python

```python
# Use black for formatting
black python/

# Use ruff for linting
ruff check python/

# Type hints for public functions
def get_plan(plan_type: str) -> Optional[Plan]:
    """Get a plan from the agent.

    Args:
        plan_type: Type of plan ("tac", "ago", "fp8")

    Returns:
        The plan if available, None otherwise
    """
    pass
```

## Project Structure

```
obuka/
├── crates/
│   ├── coordinator/     # Add coordinator features here
│   ├── agent/           # Add agent features here
│   ├── common/          # Shared types
│   └── protocol/        # Message definitions
├── python/              # Python SDK
├── tests/               # Integration tests
└── documentation/       # MkDocs documentation
```

## Adding a New Feature

### 1. Design

- Open an issue describing the feature
- Discuss approach with maintainers
- Get approval before starting

### 2. Implement

```bash
# Example: adding new planner
# 1. Add planner module
touch crates/coordinator/src/planner/new_feature.rs

# 2. Add to mod.rs
echo "pub mod new_feature;" >> crates/coordinator/src/planner/mod.rs

# 3. Add configuration
# Edit crates/common/src/config.rs

# 4. Wire up in coordinator
# Edit crates/coordinator/src/state.rs
```

### 3. Test

```rust
// Add unit tests in the module
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_feature() {
        // ...
    }
}

// Add integration test
// tests/new_feature_test.rs
#[tokio::test]
async fn test_new_feature_e2e() {
    // ...
}
```

### 4. Document

- Add to relevant docs in `documentation/docs/`
- Update API reference if needed
- Add example if helpful

## Testing Guidelines

### Unit Tests

- Test individual functions
- Use meaningful assertions
- Cover edge cases

```rust
#[test]
fn test_empty_topology() {
    let topology = TopologySnapshot::default();
    let result = generate_plan(&topology);
    assert!(result.is_err());
}
```

### Integration Tests

- Test component interactions
- Use test helpers
- Clean up resources

```rust
#[tokio::test]
async fn test_feature_integration() {
    let coordinator = CoordinatorHandle::spawn().await;
    // ...
    // Cleanup is automatic via Drop
}
```

## Documentation

### Code Documentation

```rust
/// Short description.
///
/// Longer description if needed.
///
/// # Examples
///
/// ```rust
/// let plan = generate_plan(&topology)?;
/// assert!(plan.is_valid());
/// ```
///
/// # Errors
///
/// Returns `Error::InvalidTopology` if topology is empty.
pub fn generate_plan(topology: &TopologySnapshot) -> Result<Plan, Error> {
    // ...
}
```

### User Documentation

- Add to `documentation/docs/`
- Use MkDocs Material features (admonitions, tabs, etc.)
- Include code examples

## Pull Request Checklist

Before submitting:

- [ ] Tests pass (`cargo test`)
- [ ] Clippy clean (`cargo clippy -- -D warnings`)
- [ ] Code formatted (`cargo fmt`)
- [ ] Documentation updated
- [ ] Commit messages follow convention
- [ ] PR description explains changes

## Code Review

PRs require approval from maintainers. Expect feedback on:

- Code quality and style
- Test coverage
- Documentation
- Performance implications

## Release Process

Releases are managed by maintainers:

1. Update version in `Cargo.toml`
2. Update CHANGELOG.md
3. Tag release
4. CI builds and publishes

## Getting Help

- **Questions**: Open a Discussion on GitHub
- **Bugs**: Open an Issue
- **Features**: Open an Issue first to discuss

## Code of Conduct

Be respectful and constructive. We're all here to build something useful together.
