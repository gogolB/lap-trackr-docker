"""Stream Deck daemon -- physical bench controls for lap-trackr.

Polls ``GET /station/status`` and renders stateful pages on the deck's LCD
keys (idle / recording / busy / post-session); key presses call the
``/station/*`` action endpoints, which execute as the station user (the most
recent web login) server-side. This process authenticates with the shared
``STATION_TOKEN`` only -- it never holds user passwords or JWTs.

Runs headless: discovery retries forever while the deck is unplugged, device
I/O errors trigger re-discovery, and SIGTERM blanks the keys and closes the
device cleanly.
"""

from __future__ import annotations

import logging
import queue
import signal
import sys
import textwrap
import time

from StreamDeck.DeviceManager import DeviceManager

from app.api_client import StationAPIError, StationClient
from app.config import (
    API_URL,
    BRIGHTNESS,
    DEVICE_RETRY_SECONDS,
    HTTP_TIMEOUT_SECONDS,
    POLL_INTERVAL,
    STATION_TOKEN,
)
from app.layout import (
    CONFIRM_ACTIONS,
    CONFIRM_TILE,
    CONFIRM_WINDOW_SECONDS,
    DEBOUNCE_SECONDS,
    FLASH_SECONDS,
    RED,
    build_tiles,
    resolve_page,
)
from app.render import BLANK, Tile, render_tile

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("streamdeck.main")

# Main-loop cadence: fast enough for a ticking elapsed clock and snappy
# button feedback, far slower than the LCD write budget.
TICK_SECONDS = 0.15

WORKING_TILE = Tile(lines=("…",), big=True)

_shutdown = False


def _handle_signal(signum, frame):
    global _shutdown
    _shutdown = True
    logger.info("Received signal %s, shutting down", signum)


def _error_tile(message: str) -> Tile:
    """A short red message tile for flashing API errors on the pressed key."""
    lines = textwrap.wrap(message, width=11)[:4] or ["error"]
    return Tile(lines=tuple(lines), bg=RED, fg="#ffffff")


class DeckUI:
    """Owns one opened deck: polling, page rendering and press handling."""

    def __init__(self, deck, client: StationClient):
        self.deck = deck
        self.client = client
        self.presses: queue.Queue[tuple[int, float]] = queue.Queue()
        self.rendered: dict[int, Tile] = {}
        self.status: dict | None = None
        self.last_poll = float("-inf")
        self.last_press: dict[int, float] = {}
        # (action, key, expires_at); START/STOP need a second press within
        # the confirm window to avoid accidental session churn.
        self.pending_confirm: tuple[str, int, float] | None = None
        # (key, tile, until): flashes an API error on the pressed key.
        self.flash: tuple[int, Tile, float] | None = None

    # -- device callbacks (run on the library's reader thread) ---------------

    def _on_key(self, _deck, key: int, pressed: bool) -> None:
        if pressed:
            self.presses.put((key, time.monotonic()))

    # -- main loop ------------------------------------------------------------

    def run(self) -> None:
        self.deck.set_key_callback(self._on_key)
        while not _shutdown:
            now = time.monotonic()
            if now - self.last_poll >= POLL_INTERVAL:
                self._poll()
                self.last_poll = now
            self._handle_presses()
            self._render()
            time.sleep(TICK_SECONDS)

    def _poll(self) -> None:
        try:
            self.status = self.client.status()
        except StationAPIError as exc:
            if self.status is not None:
                logger.warning("Status poll failed: %s", exc)
            self.status = None

    # -- key presses ----------------------------------------------------------

    def _handle_presses(self) -> None:
        while True:
            try:
                key, pressed_at = self.presses.get_nowait()
            except queue.Empty:
                return
            if pressed_at - self.last_press.get(key, float("-inf")) < DEBOUNCE_SECONDS:
                continue
            self.last_press[key] = pressed_at

            _, actions = build_tiles(self.status, resolve_page(self.status))
            action = actions.get(key)
            if action is None:
                # Pressing any inert key cancels a pending confirmation.
                self.pending_confirm = None
                continue

            now = time.monotonic()
            if action in CONFIRM_ACTIONS:
                pending = self.pending_confirm
                if pending and pending[0] == action and now < pending[2]:
                    self.pending_confirm = None
                    self._execute(action, key)
                else:
                    self.pending_confirm = (action, key, now + CONFIRM_WINDOW_SECONDS)
            else:
                self._execute(action, key)

    def _execute(self, action: str, key: int) -> None:
        self._set_key(key, WORKING_TILE)  # immediate feedback while the call runs
        try:
            if action == "start":
                self.client.start_recording()
            elif action == "stop":
                self.client.stop_recording()
            elif action == "grade":
                self.client.grade()
            elif action == "retry":
                self.client.retry()
            logger.info("Station action '%s' succeeded", action)
        except StationAPIError as exc:
            logger.warning("Station action '%s' failed: %s", action, exc)
            self.flash = (key, _error_tile(str(exc)), time.monotonic() + FLASH_SECONDS)
        # Re-poll immediately so the page reflects the new session state.
        self.last_poll = float("-inf")

    # -- rendering ------------------------------------------------------------

    def _render(self) -> None:
        now = time.monotonic()
        blink = int(time.time()) % 2 == 0
        tiles, _ = build_tiles(self.status, resolve_page(self.status), blink=blink)

        if self.pending_confirm:
            action, key, expires = self.pending_confirm
            if now >= expires:
                self.pending_confirm = None
            else:
                tiles[key] = CONFIRM_TILE
        if self.flash:
            key, tile, until = self.flash
            if now >= until:
                self.flash = None
            else:
                tiles[key] = tile

        for key in range(self.deck.key_count()):
            self._set_key(key, tiles.get(key, BLANK))

    def _set_key(self, key: int, tile: Tile) -> None:
        if self.rendered.get(key) == tile:
            return
        image = render_tile(self.deck, tile)
        with self.deck:
            self.deck.set_key_image(key, image)
        self.rendered[key] = tile


def _open_deck():
    """Block until a Stream Deck is plugged in (or shutdown); return it opened."""
    announced = False
    while not _shutdown:
        try:
            decks = [d for d in DeviceManager().enumerate() if d.is_visual()]
        except Exception as exc:
            logger.warning("USB enumeration failed: %s", exc)
            decks = []
        if decks:
            deck = decks[0]
            deck.open()
            deck.reset()
            deck.set_brightness(BRIGHTNESS)
            logger.info(
                "Opened %s (serial %s, %d keys)",
                deck.deck_type(),
                deck.get_serial_number(),
                deck.key_count(),
            )
            return deck
        if not announced:
            logger.info(
                "No Stream Deck found; retrying every %.0fs (is it plugged in, "
                "and is the udev rule installed?)",
                DEVICE_RETRY_SECONDS,
            )
            announced = True
        time.sleep(DEVICE_RETRY_SECONDS)
    return None


def _close_deck(deck) -> None:
    """Blank and release the device; never raises (deck may be unplugged)."""
    try:
        with deck:
            deck.reset()
            deck.set_brightness(0)
            deck.close()
    except Exception:
        logger.warning("Error while closing deck (already unplugged?)", exc_info=True)


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    if not STATION_TOKEN:
        logger.critical(
            "STATION_TOKEN is not set -- the deck cannot call the station API. "
            "Exiting."
        )
        sys.exit(1)

    client = StationClient(API_URL, STATION_TOKEN, timeout=HTTP_TIMEOUT_SECONDS)
    logger.info("Station API at %s, polling every %.1fs", API_URL, POLL_INTERVAL)

    try:
        while not _shutdown:
            deck = _open_deck()
            if deck is None:
                break
            try:
                DeckUI(deck, client).run()
            except Exception:
                logger.exception("Deck I/O error; assuming unplug, rediscovering")
            finally:
                _close_deck(deck)
            if not _shutdown:
                time.sleep(DEVICE_RETRY_SECONDS)
    finally:
        client.close()
    logger.info("Stream Deck daemon stopped")


if __name__ == "__main__":
    main()
