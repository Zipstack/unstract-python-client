# unstract-python-client
[![PyPI - Downloads](https://img.shields.io/pypi/dm/unstract-client)](https://pypi.org/project/unstract-client/)
[![Python Version from PEP 621 TOML](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FZipstack%2Funstract-python-client%2Fmain%2Fpyproject.toml)
](https://pypi.org/project/unstract-client/)
[![PyPI - Version](https://img.shields.io/pypi/v/unstract-client)](https://pypi.org/project/unstract-client/)

Python client for the Unstract LLM-powered structured data extraction platform


## Installation

You can install the Unstract Python Client using pip:

```bash
pip install unstract-client
```

## Usage

First, import the `APIDeploymentsClient` from the `client` module:

```python
from unstract.api_deployments.client import APIDeploymentsClient
```

Then, create an instance of the `APIDeploymentsClient`:

```python
client = APIDeploymentsClient(api_url="url", api_key="your_api_key")
```

> **Note:** Pass the raw API key **without** the `"Bearer "` prefix — the client adds it automatically.

Now, you can use the client to interact with the Unstract API deployments API:

```python
try:
    adc = APIDeploymentsClient(
        api_url=os.getenv("UNSTRACT_API_URL"),
        api_key=os.getenv("UNSTRACT_API_DEPLOYMENT_KEY"),
        api_timeout=10,
        logging_level="DEBUG",
        include_metadata=False # optional
    )
    # Replace files with pdfs
    response = adc.structure_file(
        ["<files>"]
    )
    print(response)
    if response["pending"]:
        while True:
            p_response = adc.check_execution_status(
                response["status_check_api_endpoint"]
            )
            print(p_response)
            if not p_response["pending"]:
                break
            print("Sleeping and checking again in 5 seconds..")
            time.sleep(5)
except APIDeploymentsClientException as e:
    print(e)
```

## Parameter Details

`api_url`: The URL of the Unstract API deployment.
`api_key`: Your raw API key. **Do not** include the `"Bearer "` prefix — the client adds it automatically.
`api_timeout`: Backend execution mode sent with the request (see `timeout` on `structure_file`). `0` or below queues the execution and returns immediately; above it the call runs synchronously and the value bounds how long the backend waits. This is not a socket timeout — pass `transport_timeout` for that.
`logging_level`: Set logging verbosity (e.g., "`DEBUG`").
`include_metadata`: If set to `True`, the response will include additional metadata (cost, tokens consumed and context) for each call made by the Prompt Studio exported tool.
`transport_timeout`: Socket timeout in seconds (keyword-only). Left unset, a stalled connection blocks forever, which is what earlier releases did.

## Closing the client

The client reuses connections between calls, so release them when you are done
with it — either by calling `close()`, or by using it as a context manager:

```python
with APIDeploymentsClient(api_url="url", api_key="your_api_key") as adc:
    response = adc.structure_file(["<file>"])
```

A long-lived client can be left open; one built per job should be closed.

## Retry Configuration

The client includes built-in exponential backoff retry with the following behavior:

- **Async mode** (`api_timeout` of `0` or below): POST requests are retried on transient failures (5xx, 429) and connection errors, since the server returns immediately after queuing.
- **Sync mode** (`api_timeout > 0`, the default): POST requests are **not** retried, because the server blocks during processing — a failure may mean the request was processed but the response was lost.
- **Status polling** (`check_execution_status`): GET requests are always retried, as they are idempotent.

Retries are enabled by default and can be customized:

```python
client = APIDeploymentsClient(
    api_url="url",
    api_key="your_api_key",
    max_retries=4,       # Max retry attempts (default: 4, set to 0 to disable)
    initial_delay=2.0,   # Initial delay in seconds (default: 2.0)
    max_delay=60.0,      # Maximum delay cap in seconds (default: 60.0)
    backoff_factor=2.0,  # Multiplier per retry (default: 2.0)
)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_retries` | `4` | Maximum number of retry attempts. Set to `0` to disable retries. |
| `initial_delay` | `2.0` | Initial delay in seconds before the first retry. |
| `max_delay` | `60.0` | Maximum delay cap in seconds between retries. |
| `backoff_factor` | `2.0` | Multiplier applied to the delay for each subsequent retry. |

The retry logic uses exponential backoff with full jitter and respects the `Retry-After` header on 429 responses.


## Listing deployments with a platform key

`PlatformKeyClient` takes a **platform** API key, not a deployment key, and reads
the account that key belongs to. It cannot run a deployment.

```python
from unstract.api_deployments import PlatformKeyClient

with PlatformKeyClient("https://us-central.unstract.com", "your_platform_key") as client:
    org_id = client.whoami()["organization_id"]
    page = client.list_deployments(org_id, page_size=50)
    for deployment in page["results"]:
        print(deployment["api_name"], deployment["api_endpoint"])
```

Follow `next` for further pages. `api_key` falls back to `$UNSTRACT_PLATFORM_KEY`.

## Agentic Extraction

`AgenticExtractClient` runs the Agentic Extraction API — extraction against a
key-value schema. It takes an **Agent-KV** key, which is neither a deployment key
nor a platform key, so it is a third client rather than a method on either of the
others. `api_key` falls back to `$UNSTRACT_AGENT_KV_KEY`.

```python
from unstract.api_deployments import AgenticExtractClient

with AgenticExtractClient("https://us-central.unstract.com", "your_agent_kv_key") as client:
    handle = client.submit(["my_extractor"], files="invoice.pdf")
    client.wait_for(handle["job_id"])
    result = client.result(handle["job_id"])
    print(result["extractors"]["my_extractor"])
```

### Several documents at once

Up to 32 documents in one request. Each becomes its own job with its own id,
status and result; one `batch_id` groups them.

```python
batch = client.submit(["my_extractor"], files=["a.pdf", "b.pdf", "c.pdf"])
print(batch["batch_id"])
for job in client.batch_status(batch["batch_id"])["jobs"]:
    print(job["job_id"], job["status"])
```

`files` takes paths, open binary file-likes, or `File` objects. `presigned_urls`
has the server fetch the documents from your own bucket instead, and combines
with `files` against the same cap of 32.

### Concurrency: the server queues for you

Your organization has a limit on how many jobs extract **concurrently**. Submits
past it are accepted and sit `PENDING`, then dispatch as slots free — so you do
not have to pace a batch against the limit, and a 429 from a submit does not
mean a full pool.

It does not always mean your request rate either. Read `err.code` on the
`AgenticExtractError`: `key_rate_limit_exceeded` is the per-key request rate
(60/minute by default) and carries an exact `Retry-After` the client honours;
`queue_full` means your organization is at its bound on jobs *waiting*, carries
no `Retry-After`, and asks you to let jobs finish rather than resubmit.

Status, result and log reads are not rate-limited, so polling is safe. For many
more documents than one request holds, `bounded_submit` paces the submits
themselves:

```python
results = client.bounded_submit(
    [{"extractors": ["my_extractor"], "files": name} for name in many_files],
    slots=4,
)
```

`slots` bounds how many submits are in flight at once, which keeps a large
batch from opening a connection per document; it is not a cap on requests per
minute, so fast replies can still reach the per-key limit.

Results come back in input order, each either the submit's response or
`{"error": "..."}` for one that was refused, so a single bad request does not
discard the accepted ones. Prefer one multi-document `submit` where it fits: 32
documents in one request counts once against the rate limit, not 32 times.

Pass `webhook_url` to be called on completion instead of polling.

### Shaping the response

`include_metadata`, `include_metrics` and `include_extracted_text` shape the
**response**, not the job, so the same job can be read twice at two shapes.
`include_extracted_text` defaults to off — it is the largest field a result
carries.

### Extraction priority

`extraction_priority` is `"text"` or `"image"`. Left unset nothing is sent and
the server's default applies, which is what you want unless a document's text
layer is wrong — a scan with a bad OCR layer underneath it is the case for
`"image"`.

### Human review

`hitl_queue_name` pushes the completed extraction to a review queue, and
`hitl_rules` decides which completed jobs get pushed. `hitl_packet_id` puts it in
a review packet instead, which beats both — a packet push is unconditional, and
passing `hitl_rules` alongside it is rejected.

## Errors

Every error either client raises derives from `UnstractError`:

| Exception | Raised by |
|-----------|-----------|
| `UnstractError` | base of both — catch this to catch everything |
| `APIDeploymentError` | `APIDeploymentsClient` |
| `PlatformClientError` | `PlatformKeyClient` |
| `AgenticExtractError` | `AgenticExtractClient` |
| `AgenticExtractQueueTimeout` | a job the server failed for waiting too long for a free concurrency slot — nothing was wrong with the request, so resubmit later |

`APIDeploymentsClientException` is an alias of `UnstractError`, so existing
`except` clauses keep working.

Transport failures are raised as the `requests` exception types
(`ConnectionError`, `Timeout`, and friends) rather than the httpx ones.

## Internals

`unstract.api_deployments._sdk_docstudio` is generated from the deployment API's
OpenAPI spec by `tools/gen_sdk.sh` and is an implementation detail of the
transport. `APIDeploymentsClient`, `PlatformKeyClient` and
`AgenticExtractClient` are the supported surface — import from those, or from the response models re-exported alongside
them, not from the generated tree, which is regenerated wholesale whenever the
spec moves.

## Cloning an organization

Installing `unstract-client` also provides a clone command. This package no
longer installs an `unstract` console script, so invoke it as a module:

```bash
pip install unstract-client
python -m unstract.clone --help
```

### `python -m unstract.clone clone`

Clones an organization's resources to another org, on the same or a different
deployment (e.g. promote **dev** → **QA** → **prod**). Covers adapters,
connectors, workflows, pipelines, API deployments, Prompt Studio projects and
their files, user groups, and sharing state (users matched by email, groups by
name).

Authenticates with each org admin's **Platform API key**; prefer the env vars
so keys never land in shell history:

```bash
export UNSTRACT_SRC_PLATFORM_KEY="<source platform key>"
export UNSTRACT_TGT_PLATFORM_KEY="<target platform key>"

python -m unstract.clone clone \
  --source-url https://dev.example.com --source-org org_dev123 \
  --target-url https://qa.example.com --target-org org_qa456 \
  --dry-run
```

Drop `--dry-run` to perform the clone.

| Option | Description |
|--------|-------------|
| `--dry-run` | Plan only; nothing is written. |
| `--include` / `--exclude` | Comma-separated phases to run / skip. |
| `--on-name-conflict` | `adopt` (default) reuses like-named target resources; `abort` stops. |
| `--clone-group-members` | Also add group members on target, matched by email. |
| `--source-key` / `--target-key` | Platform API keys, if not set via env vars. |
| `--api-prefix` | Backend URL prefix (default `api/v1`). |

Re-runs are idempotent: existing target resources are adopted by name, so a
failed run can be resumed by re-running the same command.

| Exit code | Meaning |
|------|---------|
| `0` | Success. |
| `1` | Completed with failures — see the printed report. |
| `2` | Could not run (setup error or `--on-name-conflict=abort` collision). |

#### Compatibility

Cloning is capability-probed: each phase checks for its endpoint on the
source and target, and clones only what both orgs support. A capability missing on
either side is reported and skipped — the run never fails because of a version
difference. Cloning a newer source into an older target therefore drops the entity
types the target lacks (listed in the end-of-run report).

- Run the source and target on the same (or a newer-target) Unstract build.
- Use `unstract-client >= 1.4.0`, the first release that ships the clone command.

## Questions and Feedback

On Slack, [join great conversations](https://join-slack.unstract.com/) around LLMs, their ecosystem and leveraging them to automate the previously unautomatable!

[Unstract Cloud](https://unstract.com/): Signup and Try!

[Unstract developer documentation](https://docs.unstract.com/): Learn more about Unstract and its API.
