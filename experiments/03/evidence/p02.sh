p=/fusiontrackdata/results/02_source_recovery
cat "$p"/{source_recovery_report.md,cpu.log,cuda.log,parity.log,changes.patch}
git apply --check --reverse "$p/changes.patch"
git -C "$M" status --short; git -C "$M" rev-parse HEAD
