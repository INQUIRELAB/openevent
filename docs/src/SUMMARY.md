# Summary

[Introduction](index.md)

---

# Getting started

- [Quickstart](quickstart.md)
- [Gallery](gallery.md)
- [Getting started](getting-started/index.md)
  - [Installing on x86 Linux](getting-started/install-x86.md)
  - [Raspberry Pi 5](getting-started/install-pi5.md)
  - [Jetson](getting-started/install-jetson.md)
  - [Your first file](getting-started/first-file.md)
  - [Your first live capture](getting-started/first-live.md)

# Concepts

- [Events and sinks](concepts/events.md)
- [File formats](concepts/formats.md)
- [Loss ledger](concepts/loss-ledger.md)
- [Completion: complete, uncertain, clean and durable](concepts/completion.md)
- [Live buffers: leases, copies, credits and overflow](concepts/live-buffers.md)
- [Clocks and epochs](concepts/clocks-epochs.md)

# Guides: File Reading

- [Reading RAW files](guides/read-raw.md)
- [Reading DAT files](guides/read-dat.md)
- [Reading AEDAT 4 files](guides/read-aedat4.md)
- [Reading HDF5/ECF files](guides/read-hdf5.md)
- [Dataset event lists](guides/dataset-files.md)
- [Recovering archives](guides/read-archive.md)
- [Certifying time windows](guides/certify-windows.md)

# Guides: Live

- [Operating a live camera](guides/live-camera.md)
- [USB cameras: setup and doctor](guides/usb-cameras.md)
- [Recording a live session](guides/record.md)
- [Replaying recordings](guides/replay.md)
- [Live sources over a network](guides/network-sources.md)
- [Events from any video or image folder](simulate.md)

# Guides: Processing

- [Filtering events](guides/filters.md)
- [Building representations](guides/representations.md)
- [Event operations: one signature](ops.md)

# Guides: Python

- [Installing the Python package](guides/python-install.md)
- [Open and show any source](guides/python-open-show.md)
- [Reading event streams](guides/python-read-stream.md)
- [Filters, representations and persistence](guides/python-process.md)
- [Arrow, Polars and DuckDB](guides/python-arrow.md)
- [PyTorch tensors and datasets](guides/python-torch.md)
- [Bridges to PyTorch, Lightning, Hugging Face, Arrow, Tonic, OpenEB and ROS 2](guides/python-bridges.md)
- [Live capture in Python](guides/python-live.md)

# Migrating

- [From OpenEB Python](migration/openeb.md)
- [From evlib](migration/evlib.md)
- [From AEStream](migration/aestream.md)
- [From Tonic](migration/tonic.md)
- [From expelliarmus](migration/expelliarmus.md)

# Guides: Operation

- [Studio](guides/studio.md)
- [Unattended operation](guides/unattended.md)

# Reference

- [Command line](reference/cli.md)
- [Reader errors](reference/errors-readers.md)
- [Runtime errors](reference/errors-runtime.md)
- [Storage errors](reference/errors-storage.md)
- [Cause codes](reference/cause-codes.md)
- [Configuration](reference/configuration.md)
- [Feature flags and platform gates](reference/features.md)
- [Rust API](reference/rust-api.md)
- [Python API](reference/python-api.md)
  - [Module reference](reference/python/index.md)
    - [event_vision_sdk.agent](reference/python/event_vision_sdk.agent.md)
    - [event_vision_sdk.archive](reference/python/event_vision_sdk.archive.md)
    - [event_vision_sdk.arrow](reference/python/event_vision_sdk.arrow.md)
    - [event_vision_sdk.datasets](reference/python/event_vision_sdk.datasets.md)
    - [event_vision_sdk.evidence](reference/python/event_vision_sdk.evidence.md)
    - [event_vision_sdk.hf](reference/python/event_vision_sdk.hf.md)
    - [event_vision_sdk.lightning](reference/python/event_vision_sdk.lightning.md)
    - [event_vision_sdk.live](reference/python/event_vision_sdk.live.md)
    - [Event Vision SDK](reference/python/event_vision_sdk.md)
    - [event_vision_sdk.metrics](reference/python/event_vision_sdk.metrics.md)
    - [event_vision_sdk.models](reference/python/event_vision_sdk.models.md)
    - [event_vision_sdk.openeb](reference/python/event_vision_sdk.openeb.md)
    - [event_vision_sdk.ops](reference/python/event_vision_sdk.ops.md)
    - [event_vision_sdk.repr](reference/python/event_vision_sdk.repr.md)
    - [event_vision_sdk.tonic](reference/python/event_vision_sdk.tonic.md)
    - [event_vision_sdk.torch](reference/python/event_vision_sdk.torch.md)
    - [event_vision_sdk.transforms](reference/python/event_vision_sdk.transforms.md)
- [Studio API](reference/studio-api.md)
- [Written file formats](reference/written-formats.md)
- [Tensor receipts](reference/receipts.md)
- [Format registry and plug-ins](reference/format-registry.md)
- [RAW, DAT and EVCD formats](reference/formats/raw-dat-evcd.md)
- [Contract wire format](reference/formats/contract-wire.md)
- [Archive and XDC1 format](reference/formats/archive-xdc1.md)
- [Reports and ledger files](reference/formats/reports.md)

# Benchmarks

- [Compare readers on your own file](benchmarks/compare.md)

# Platforms

- [Platform support](platforms/support.md)
- [Live capture on Linux](platforms/linux-live.md)
- [Embedded and FPGA targets](platforms/embedded-fpga.md)

# Architecture

- [Crate map](architecture/crate-map.md)
- [Data flow](architecture/data-flow.md)

# Contributing

- [Contributing](contributing/index.md)
  - [The test gate](contributing/test-gate.md)
  - [Adding a backend](contributing/backend.md)
  - [Public API evolution](contributing/api-evolution.md)
  - [Release](contributing/release.md)

# Appendix

- [Glossary](appendix/glossary.md)
- [Known limitations](appendix/limitations.md)
