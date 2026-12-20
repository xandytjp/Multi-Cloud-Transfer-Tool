# Multi-Cloud Transfer Tool (Colab Rclone Fork)

Domain vocabulary for running reliable cloud-to-cloud Rclone operations inside ephemeral Google Colab runtimes without exhausting memory, disk cache, or browser resources.

## Language

**Rclone Remote**:
A named cloud storage endpoint defined in a user's Rclone configuration.
_Avoid_: cloud, drive, account

**Direct Remote Transfer**:
A cloud-to-cloud operation executed directly between two **Rclone Remotes** using remote syntax (`remote:path`), bypassing local filesystem mounts.
_Avoid_: cloud copy, local transfer, rclone transfer

**FUSE Mount Path**:
A local directory exposed through a FUSE filesystem inside the runtime, either by mounting an **Rclone Remote** or by mounting Google Drive through DriveFS.
_Avoid_: mounted drive, local path, drive folder

**Config Secret**:
A persistent Google Colab secret holding the user's Rclone configuration so **Rclone Remotes** are restored into a runtime without mounting Google Drive.
_Avoid_: env var, token string, drive config

**Colab Safe Profile**:
The default concurrency, buffer, chunk, transaction-rate, and logging limits calibrated to keep a **Direct Remote Transfer** stable within a standard Google Colab runtime and browser tab.
_Avoid_: default flags, low-memory mode

**Dry Run Summary**:
A compact report displayed in the notebook output after redirecting full dry-run output to a log file, preventing browser memory exhaustion.
_Avoid_: dry-run output, verbose preview
