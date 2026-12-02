# Phoenix bounded greedy profile

This separate executable runs the exact P1 proposer with a compact Q5_K head
and W2–W4 verification from `joint-32`. It is **not the 200K API server**.
It accepts native text `GEN` on stdin and `QUIT`; unpenalized greedy only,
8K allocated Q8 KV, with hot prefix parking but no disk-session protocol.
The worker refuses other policies rather than serving them incorrectly.

On Phoenix: `~/.local/libexec/strata/loop-behind-8k-f5312f5fa2d3/run`.
No changes to systemd, the production worker path, client settings or model
weights. Do not start a second resident model alongside the production one.
The following example uses the same service-stop, GPU-lock, recovery and
service-reload guard as the measurements. It runs one fully graded multi-turn
request; choose a fresh run name:

```bash
cd ~/.cache/opencode-tmp/opencode/polystrata-runs/rdna3-loop-behind
bash src/run.sh manual-8k-01 bash -ec '
  export LB_PINNED_LAUNCHER=1
  "$py" src/warm-qual.py "$HOME/.local/libexec/strata/loop-behind-8k-f5312f5fa2d3/run" all "$out/grade"'
```

For native clients: inside that guard run the same `run` executable without
arguments and connect its stdin/stdout to the native protocol client. This is
not an HTTP listener. The wrapper reads the installed model/runtime paths and
uses the measured profile; it does not stop or start any service itself.
`install-opt-in.sh` verifies the measured binary and ranked vocabulary checksums
before copying them into a new, owner-only versioned directory. The private
rebuild procedure is in [weak-head-guide.md](weak-head-guide.md): use the
`--warm` form of the relinker for this profile. A new build requires new ID,
warm-state and timing checks; do not substitute a different ELF under this hash.

**What is pinned:** the installer checks the ELF and ranked vocabulary. The
launcher checks the model filename, not its contents, and reads the current
service environment and runtime paths. The qualified GGUF SHA-256 is
`8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
If the model, TheRock libraries or service settings change, check the hash
and re-run the comparison before relying on these results.
