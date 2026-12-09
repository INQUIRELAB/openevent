# Evolving the public API

Mark public error enums, loss causes, configuration choices and diagnostic
states `#[non_exhaustive]` when new cases may be added. Downstream matches
must retain a wildcard arm that reports an unknown case or propagates its
error. Never turn an unknown loss cause into a clean result. A receive loop
that gets an unknown `RecvError` treats the lane as closed; a configuration
request that gets an unknown `ConfigError` is reported as refused.

Mark public structs that report results or diagnostics and may gain fields
`#[non_exhaustive]`: health snapshots, counters, recovery reports and
mappings. Outside the defining crate such a struct is read field by field. A
test double starts from `Default` (`Health::default()`, `DecodeCounters::default()`)
and assigns the fields it needs; struct update syntax and struct literals are
unavailable outside the defining crate. A mapping is constructed with
`HostMapping::fit`; its existing fields remain readable.

Keep protocol primitives, identifier newtypes and fixed mathematical products
exhaustive when their complete shape is the contract. `WireError` stays
exhaustive because each variant has a numeric refusal code in the archive
format; changing it is a format change. Document that choice when adding one.
Changing a fixed shape requires a versioned API change.

Structs that callers build as input stay exhaustive until they have builder or
setter methods: `session::Config`, `Supervise`, `Limits`, `record::Settings`,
`StorageDecl`, `SourceRates`, the representation configurations, the filter
configuration and its parts, the backend `Options`, `Faults` and `ReplayLimits`,
and `DecodeBudget`. The book and most callers build them with
`Type { field: value, ..Type::default() }`, which `#[non_exhaustive]` forbids
outside the defining crate, so marking them first would rewrite every example
and test at once. When one gains builder methods, mark it and move its callers
in the same change.

The gate checks the list. `api_extensibility` compiles a downstream crate that
names every variant of each marked enum, or every field of each marked struct,
without a wildcard; each type must be rejected, and removing the attribute
from any listed type fails the check.

An attribute change can itself break consumers. Compile the full workspace,
the Python binding, Studio and the book examples before release, and migrate
the callers in the same change.
