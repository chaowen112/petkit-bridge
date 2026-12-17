# PetKit YOLO viewer

Mac-native YOLO inference and a browser view for a PetKit camera already integrated with Home Assistant. Uses Apple MPS when available; CPU fallback otherwise.

## Data path

```text
HA PetKit integration --signed WHEP--> lightweight go2rtc relay on HA's LAN
      --> authenticated RTSP --> YOLO/MPS on Mac --> token-protected MJPEG page
```

Only the small stream relay runs beside HA; YOLO inference stays on the Mac. The HA PetKit integration registers its signed WHEP source with go2rtc, so the viewer needs no HA token or second PetKit login.

## One-time setup

1. Run a small go2rtc service on the same trusted LAN network as HA (a macvlan network works well). Require Basic Auth for both the API and RTSP; do not expose either port to the WAN. Make the API and RTSP ports reachable only on the private LAN.
2. In Home Assistant's `configuration.yaml`, point the `go2rtc:` integration at the relay's LAN IP and set the matching API credentials:

   ```yaml
   go2rtc:
     url: http://<GO2RTC_LAN_IP>:1984
     username: "<GO2RTC_API_USERNAME>"
     password: "<GO2RTC_API_PASSWORD>"
   ```

   Back up the file and restart HA after this change. HA will register the PetKit stream with go2rtc using its signed WHEP URL.
3. Copy `.env.example` to `.env`; set `GO2RTC_API_URL`, `GO2RTC_RTSP_BASE_URL`, API username/password, and both viewer host fields to the Mac's LAN IP if you want phone access. Keep `.env` private; `run_local.py` enforces mode `0600`.
4. Install dependencies once: `uv sync`.
5. Start the viewer: `uv run python run_local.py`. It verifies the authenticated go2rtc API, detects the HA-registered `petkit_…` stream, and prints a link.
6. Open the link from a trusted device on the home LAN. The viewer requires an unguessable path token; do not publish it through the router or an unauthenticated public proxy.

The RTSP password stays in the local `.env`; `run_local.py` builds the URL in memory, and the status endpoint redacts user/password/query data. The Mac performs inference and serves the annotated stream; go2rtc only relays the PetKit feed. The relay's API and RTSP endpoints must both require Basic Auth. The viewer filters out the YOLO `bowl` class before drawing detections; `cat` and other classes remain enabled.

If HA has multiple PetKit cameras, set `YOLO_STREAM_NAME` to the intended stream name. If no PetKit stream appears, check that HA's `go2rtc:` URL and credentials match the relay, and that the relay can reach HA on its LAN address. The first YOLO inference downloads `yolo11n.pt` if it is not cached and needs internet access.

## Cat alerts to Telegram

Set `YOLO_CAT_ALERT_TARGET=telegram:<chat_id>[:<thread_id>]` in the private `.env` to send an annotated JPEG when YOLO detects a cat. The viewer uses the already configured `hermes send` Telegram transport; no Telegram bot token is copied into this project. Default cat-alert confidence threshold is `0.3` (30%); cooldown has a hard minimum of 10 seconds, so continuous detections send at most one photo every 10 seconds. No video is sent. Use `hermes send --list telegram` to inspect configured targets.

## Headless macOS service

Use a **system LaunchDaemon** with `UserName` set to the ordinary viewer account, not a per-login LaunchAgent. A LaunchAgent can be refused by macOS Local Network privacy even when the exact same Python command works over SSH. The launcher uses a process lock, keeps the existing `.env` and alert state, and does not print the bearer URL.

From the viewer checkout, as the intended non-root service user:

```sh
umask 077
mkdir -p "$HOME/.local/state/petcam"
plist="$HOME/.local/state/petcam/com.petkit.viewer.headless.plist"
.venv/bin/python run_headless.py --launchd-plist > "$plist"
plutil -lint "$plist"
# Pre-create stderr: the unprivileged service cannot create a file in /var/log.
if [ ! -e /var/log/petcam-headless.log ]; then
  sudo install -o "$(id -un)" -g "$(id -gn)" -m 0600 /dev/null /var/log/petcam-headless.log
fi
test -w /var/log/petcam-headless.log &&
  sudo install -o root -g wheel -m 0644 "$plist" /Library/LaunchDaemons/com.petkit.viewer.headless.plist &&
  sudo launchctl bootstrap system /Library/LaunchDaemons/com.petkit.viewer.headless.plist
```

Stop the old viewer instance during cutover so it cannot keep the listener port or process lock. Verify `sudo launchctl print system/com.petkit.viewer.headless`, confirm the worker runs as the configured non-root user, and check for advancing inference and a complete JPEG through the authenticated viewer. Stderr for the system job goes to `/var/log/petcam-headless.log`; do not put go2rtc credentials or the bearer token into the plist.

### Existing loopback SSH for stricter macOS hosts

If the system daemon running as the ordinary user still gets `Local network prohibited`, the same launcher can supervise the viewer through existing macOS Remote Login. Use this only if loopback SSH already works without an agent or a password. No new SSH server, authorized key, or global privacy exception is required. From the ordinary viewer account:

```sh
umask 077
known="$HOME/.local/state/petcam/loopback-known-hosts"
pin=$(mktemp "$known.XXXXXX")
awk '$1 == "ssh-ed25519" {print "127.0.0.1", $1, $2; found=1} END {exit !found}' \
  /etc/ssh/ssh_host_ed25519_key.pub > "$pin" &&
  ssh -F /dev/null -o BatchMode=yes -o IdentityAgent=none -o IdentitiesOnly=yes \
    -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$pin" -o GlobalKnownHostsFile=/dev/null \
    -o UpdateHostKeys=no 127.0.0.1 /usr/bin/id -un &&
  mv -n "$pin" "$known"
```

The launcher auto-selects this transport when the pin file exists; it only connects to `127.0.0.1`, disables forwarding, and uses the same user's existing default identity files. Do not start an extra worker or kill the active one until the daemon is running and its SSH worker reports that it is waiting for the viewer lock. Then stop the interim worker and verify that the daemon-backed worker owns the listener. After a server host-key rotation, verify the new system public key locally and replace the pin deliberately.

## Validation

```bash
uv run pytest -q
```

Tests cover viewer authorization, source redaction, disconnected behavior, go2rtc stream selection, URL validation, RTSP credential encoding, cat-confidence filtering, restart-safe 10-second cooldown, and mocked Hermes Telegram photo delivery. Static-image MPS inference has been verified; that is not proof that the live PetKit stream works. The live link is valid only after HA registers the stream and the Mac viewer receives real RTSP frames.
