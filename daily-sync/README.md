# Agent-Orchestor-System
Multi-agent AI system with supervisor delegation, persistent memory and human-in-the-loop escalation

## Daily publishing

The `Publish one source file daily` workflow runs at 4:00 PM India Standard Time (10:30 UTC). It publishes the next alphabetically ordered tracked file to `daily-sync/` in `DEEPIKA-AI-eng/Agent-Orchestor-System`, preserving the source path. It skips files already published and the workflow itself; it stops when all tracked files have been copied.

Add a `DESTINATION_PUSH_TOKEN` Actions secret to this repository. Use a fine-grained personal access token scoped to `DEEPIKA-AI-eng/Agent-Orchestor-System` with Contents write access. The workflow needs this secret to push commits to the destination.
