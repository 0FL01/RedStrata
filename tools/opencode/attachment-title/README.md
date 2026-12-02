# Shorter attachment input for OpenCode titles

Optional **OpenCode v2** plugin for a local Inkling worker. On the measured client, `opencode run --file`
included the entire attachment twice: once for the separate title request and once for the agent.
The worker cannot reuse that title prefix as the agent prefix because their instructions differ.

This plugin changes **only the initial title draft**, using the public `title` hook. For a named file
block longer than 16,384 UTF-16 code units it retains the filename and roughly 2,048 units from each end.
It keeps the surrounding text and still asks the **same model** to write the title. No helper model,
additional service, stored prompt, or change to the agent's context, tool calls or compaction.
Short, file-only, differently framed and nonmatching-model title drafts are left alone. A title can
miss a detail found only in the middle of a large attachment. The framing is the OpenCode v2.2.5
CLI's text format, not a way of authenticating the contents of a file.

Add this directory to `plugins` in the desired OpenCode configuration (keep existing entries):

```jsonc
{
  "plugins": [{
    "package": "/absolute/path/to/attachment-title",
    "options": { "providerID": "phoenix", "modelID": "inkling-2-mini" }
  }]
}
```

Use the provider and model IDs from **your OpenCode config**. Remove the entry to return to full-input
titles. No server flag is required. Do not autoload a duplicate from `.opencode/plugins/` as well.
On a Radeon 780M with a 2 GiB background RAM proxy, the original 200K worker completed a real 32K
read-tool task in **300.76→163.81 s** in one pair. Its title read **32,064→1,884** tokens; the main
agent still read **32,480** in both. This is less input for the auxiliary title, not a 1.8× faster
inference kernel. [Conditions, negative controls and release evidence](../../../docs/goals/2026-12-02-phoenix-native-uma.md).
