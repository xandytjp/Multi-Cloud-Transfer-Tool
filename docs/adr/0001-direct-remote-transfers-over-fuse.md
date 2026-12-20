# Direct Remote Transfers Over FUSE Mounts

Standard Google Colab runtimes provide limited RAM and local disk, and routing multi-gigabyte cloud transfers through a **FUSE Mount Path** (`rclone mount` plus Google Drive's DriveFS) causes double buffering, large VFS/DriveFS disk caches, and frequent OOM crashes. We decided to make **Direct Remote Transfer** (`remote:path`) the default workflow, load credentials through a **Config Secret** instead of mounting Google Drive, auto-convert mounted remote paths when safe, and block Google Drive mount paths unless the user explicitly opts in.

## Considered Options

- **Keep FUSE mounts as the default with smaller caches**: Rejected because even with smaller buffers, copying through two FUSE layers duplicates memory/disk I/O and still requires running DriveFS and `rclone mount` daemons in the background.
- **Remove FUSE mount support completely**: Rejected because some users still use optional mounts for lightweight interactive file browsing; keeping the mount cell with safe defaults preserves that capability without endangering transfers.

## Consequences

- Users must provide remote-style paths (`remote:path`) for transfers and configure their Rclone configuration once as a **Config Secret** (with Google Drive restore kept only as an opt-in fallback).
- Transfers involving Google Drive FUSE paths fail fast with actionable guidance listing the available Google Drive **Rclone Remotes** rather than silently guessing the wrong account.
