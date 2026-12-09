# v1.0.1 distribution checklist

## Included

- CPU inference runtime, C++ headers, tests, CMake and benchmark programs.
- Bilingual README, source guide, architecture diagrams, license and upstream attribution.
- Historical benchmark reports with machine-specific evidence references removed.
- v1.0.0 benchmark chart, 1,470 sanitized timing rows and numerical summary.
- A Git submodule link and script for obtaining and verifying pinned model assets.
- GitHub-generated source archives for the distribution tag.

## Evidence and scope

The source, build configuration and tests match the v1.0.0 technical acceptance release. The accompanying performance measurements are from that acceptance run. Published model references identify upstream sources and hashes. Historical model blobs, binaries, raw logs, credentials, and original Imagenette images are excluded from the distribution. Use model and dataset assets under terms applicable to those assets. [Source comparison](../reports/PUBLIC_RELEASE_SOURCE_DIFF.md) · [Reproduction](GITHUB_PUBLISH_GUIDE.md) · [Release benchmark](../reports/RELEASE_BENCHMARK.md)

Before changing the repository visibility, verify the rendered README, the source archive and the tag on an independent clone. Confirm the exact public contents with the owner.
