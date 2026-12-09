"""Stay subscribed to a topic while typing messages to publish.

Incoming messages print as they arrive; anything you type and enter gets
published to the same topic. Run it on two machines with the same --topic
and you have a two-way link.

  python mqtt_chat.py
  python mqtt_chat.py --topic ME193/tag
  python mqtt_chat.py --send ME193/cmd --recv ME193/tag   # different topics

Ctrl-C, Ctrl-D (Ctrl-Z then Enter on Windows), or /quit to stop.

The receiving happens on mqttlib's background network thread, so the main
thread is free to sit in input() waiting on you. That is the whole trick:
without a separate thread, blocking on input() would stall the network and
nothing would ever arrive.
"""

import argparse
import sys
import threading
import time

from mqttlib import MQTTClient

TOPIC = "ME193"
BROKER = "test.mosquitto.org"
PORT = 1883
PROMPT = "> "

# Printing from the network thread while the main thread has a half-typed
# line on screen would interleave the two. This lock plus a redraw keeps
# each message on its own line and puts your typing back underneath.
_print_lock = threading.Lock()


def show(text):
    """Print an incoming line without eating whatever is half-typed."""
    with _print_lock:
        # \r to column 0, \033[K to clear the line, then redraw the prompt.
        sys.stdout.write(f"\r\033[K{text}\n{PROMPT}")
        sys.stdout.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topic", default=TOPIC,
                   help=f"publish and subscribe here (default {TOPIC})")
    p.add_argument("--send", help="publish to this topic instead of --topic")
    p.add_argument("--recv", help="subscribe to this topic instead of --topic")
    p.add_argument("--broker", default=BROKER, help=f"broker host (default {BROKER})")
    p.add_argument("--port", type=int, default=PORT, help=f"broker port (default {PORT})")
    p.add_argument("--qos", type=int, default=0, choices=(0, 1, 2))
    p.add_argument("--name", help="prefix your messages with this name")
    args = p.parse_args()

    send_topic = args.send or args.topic
    recv_topic = args.recv or args.topic

    def on_message(topic, payload):
        stamp = time.strftime("%H:%M:%S")
        show(f"[{stamp}] {topic}: {payload}")

    print(f"  {args.broker}:{args.port}")
    print(f"  listening on {recv_topic!r}, publishing to {send_topic!r}")
    if send_topic == recv_topic:
        print("  (same topic, so you will see your own messages come back)")
    print("  type a message and press Enter. /quit to stop.\n")

    with MQTTClient(broker=args.broker, port=args.port) as client:
        client.subscribe(recv_topic, on_message, qos=args.qos)
        time.sleep(1)      # let the subscription reach the broker

        while True:
            try:
                with _print_lock:
                    sys.stdout.write(PROMPT)
                    sys.stdout.flush()
                line = input()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            line = line.strip()
            if not line:
                continue
            if line in ("/quit", "/exit", "/q"):
                break

            body = f"{args.name}: {line}" if args.name else line
            client.publish(send_topic, body, qos=args.qos)

        # Give a final publish time to leave before the `with` disconnects.
        time.sleep(0.3)
        print("  disconnected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
