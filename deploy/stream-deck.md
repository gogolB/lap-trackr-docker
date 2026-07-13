# Stream Deck bench control (Phase 5)

An Elgato Stream Deck MK.2 (15 LCD keys) plugged into the Jetson gives the
trainee physical start/stop/grade controls without touching the web UI
mid-procedure.

The deck acts as the **station user**: whoever most recently logged into the
web UI at the bench (`POST /auth/login` records this in Redis; last login
wins, no expiry). The `streamdeck` container polls `GET /station/status`
every 2 s and calls `POST /station/record/start|record/stop|grade|retry`,
authenticating with a shared `STATION_TOKEN` — it never holds user passwords
or JWTs, and every action executes as the station user server-side with the
exact same status guards as the web UI.

## Setup

### 1. Host udev rule (once, as root on the Jetson)

```bash
cp deploy/udev/99-streamdeck.rules /etc/udev/rules.d/
udevadm control --reload-rules && udevadm trigger
```

Unplug and replug the deck afterwards. The rule matches the Elgato vendor id
`0fd9` on both the usbfs and hidraw nodes and sets `MODE="0660"
GROUP="plugdev"`.

### 2. Token

Add to `.env` (the API and streamdeck services both read it):

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
# .env:
STATION_TOKEN=<the generated value>
```

The `/station/*` endpoints return **503** until `STATION_TOKEN` is set on the
API service, and the daemon refuses to start without it.

### 3. Enable the profile

The service is behind the `deck` compose profile so it does not start on
benches without the hardware:

```bash
docker compose --profile deck up -d --build
```

(Include the profile flag in any later `up`/`down` that should manage the
streamdeck container.)

## Device passthrough — why usbfs + cgroup rule

The `streamdeck` Python library uses hidapi's **libusb** backend, so the
container only needs the usbfs nodes under `/dev/bus/usb` — no hidraw. The
compose service therefore uses:

```yaml
device_cgroup_rules:
  - 'c 189:* rmw'          # USB character-device major
volumes:
  - /dev/bus/usb:/dev/bus/usb
```

rather than an explicit `devices: /dev/hidraw*` (or `/dev/bus/usb/BBB/DDD`)
entry: the deck gets a **new device node every time it re-enumerates**
(unplug/replug, USB resets), and a static `devices:` mapping would go stale
until the container restarted. Binding the whole usbfs tree keeps new nodes
visible, and the cgroup rule (major 189, any minor) keeps them accessible.
`privileged: true` is not needed and deliberately avoided — the container
keeps `no-new-privileges` and only gains USB device access.

## Page / key map

15 keys, 5 columns x 3 rows. Indices:

```
[ 0][ 1][ 2][ 3][ 4]
[ 5][ 6][ 7][ 8][ 9]
[10][11][12][13][14]
```

Shared anchors on every page: `0` = station user, `2` = state, `4` = disk
gauge (red at >= 90 % used), `7` = the single action key, `14` = "CLOUD
grading" indicator when cloud grading is enabled.

```
IDLE                          RECORDING
[USER ][    ][     ][   ][DISK]   [USER ][   ][● REC][   ][DISK]
[     ][    ][START][   ][    ]   [     ][MM:SS][STOP][  ][    ]
[LAST ][    ][     ][   ][CLOUD]  [     ][   ][name ][   ][CLOUD]

BUSY (exporting / grading)    POST (completed | failed)
[USER ][   ][EXPORT][  ][DISK]    [USER ][  ][READY|FAILED][ ][DISK]
[ 42% ][   ][      ][stage][  ]   [      ][  ][GRADE|RETRY][ ][    ]
[     ][   ][detail][   ][CLOUD]  [LAST  ][  ][           ][ ][CLOUD]
```

- **IDLE** — big green `START`; dimmed with a "log in first" hint while no
  one has logged into the web UI. `LAST` (key 10) shows the latest graded
  result: total time plus `PRELIM` (grading_mode `local_degraded`) or
  `FINAL`.
- **RECORDING** — big red `STOP`, blinking `● REC`, and an elapsed clock
  (key 6) that ticks locally between polls.
- **BUSY** — live progress from the `job_progress` hash: percent (key 6),
  stage (key 8), detail text (key 12). No actions.
- **AWAITING TIP INIT** — informational only ("click tips in the web UI");
  tip initialization needs a mouse.
- **POST** — `GRADE` (blue) when the most recent session is completed and
  awaiting grading; `RETRY` (orange) when it failed or export-failed.

**Confirm:** `START` and `STOP` need a second press within 3 s (the key turns
yellow — `PRESS AGAIN`) to avoid accidental session churn. `GRADE`/`RETRY`
fire on a single (debounced) press. API errors flash the pressed key red
with the server's message for ~3 s.

## Troubleshooting

**Deck not found (daemon logs "No Stream Deck found; retrying...")**
- Is it plugged into the Jetson (not a monitor hub that is powered off)?
  `lsusb | grep -i 0fd9` should list the device.
- The daemon retries every 5 s forever; plugging the deck in later is fine.
- Close any other software using the deck (only one process can open it).

**Permission denied opening the device**
- The udev rule is missing or was added after the deck was plugged in:
  reinstall it (step 1) and unplug/replug.
- Verify the node permissions: `ls -l /dev/bus/usb/*/*` — the deck's node
  should be `crw-rw---- root plugdev`.
- Confirm the container actually has the cgroup rule / bind mount (a stale
  container created before this compose change will not):
  `docker compose --profile deck up -d --force-recreate streamdeck`.

**Keys render but presses do nothing / flash red**
- Red flash text is the API's own error (e.g. "No station user: log into
  the web UI at this bench first", or a 409 status-guard message) — read it.
- 401 flashes mean `STATION_TOKEN` differs between the api and streamdeck
  services; 503 means it is unset on the API. Re-run
  `docker compose --profile deck up -d` after editing `.env`.

**Container exits immediately**
- `STATION_TOKEN` unset: the daemon fails fast by design. Set it in `.env`.
