"""Publish and subscribe to an MQTT topic.

MQTT is publish/subscribe: you publish to a named TOPIC, and everyone
subscribed to that topic gets it. Sender and receiver never address each
other -- the broker is the middleman and the topic string is the only thing
pairing them up.

Subscribing registers a CALLBACK: a function the library calls for you each
time a message arrives, from its background network thread.

  python mqtt_demo.py                       # publish and hear it come back
  python mqtt_demo.py --topic ME193/tag     # a different topic
  python mqtt_demo.py --listen              # subscribe only, never publish
  python mqtt_demo.py --repeat 5            # a stream of messages

Two laptops can talk by running this with the same --topic: one with
--listen, the other publishing.
"""

import argparse
import sys
import time

from mqttlib import MQTTClient

TOPIC = "ME193"
BROKER = "test.mosquitto.org"
PORT = 1883

# Robotics defaults: fire-and-forget, nothing stored. A pose that arrives
# late is worse than no pose, so redelivery is not worth paying for, and a
# retained one would hand a new subscriber a stale reading as if it were
# current.
QOS = 0
RETAIN = False

PORT_HELP = """\
broker ports (test.mosquitto.org):
  1883  plain, no password          8884  TLS, client certificate
  1884  plain, password required    8885  TLS, password required
  8883  TLS, no password            9001  websockets, unencrypted

mqttlib connects unencrypted, so it speaks 1883 (or 9001) only.

test.mosquitto.org is public and unauthenticated: anything published there
can be read by anyone in the world. Keep sensitive data off it, and pick a
specific topic so you do not collide with someone else's traffic."""


def main():
    p = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog=PORT_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topic", default=TOPIC, help=f"topic (default {TOPIC})")
    p.add_argument("--broker", default=BROKER, help=f"broker host (default {BROKER})")
    p.add_argument("--port", type=int, default=PORT, help=f"broker port (default {PORT})")
    p.add_argument("--message", default="hello world", help="what to publish")
    p.add_argument("--listen", action="store_true",
                   help="subscribe only; publish nothing")
    p.add_argument("--repeat", type=int, default=1,
                   help="publish this many messages (default 1)")
    p.add_argument("--interval", type=float, default=1.0,
                   help="seconds between messages (default 1.0)")
    p.add_argument("--index", action="store_true",
                   help="append a counter to each message")
    p.add_argument("--qos", type=int, default=QOS, choices=(0, 1, 2),
                   help="0 at-most-once, 1 at-least-once, 2 exactly-once (default 0)")
    p.add_argument("--retain", action="store_true",
                   help="broker stores this message and hands it to future subscribers")
    args = p.parse_args()

    def on_message(topic, payload):
        print(f"  Got it back: [{topic}] {payload}")

    print(f"  {args.broker}:{args.port}  topic {args.topic!r}")

    with MQTTClient(broker=args.broker, port=args.port) as client:
        # connect() already waited for the broker to confirm, but the
        # subscription is itself a message that has to get there and be
        # registered. Publishing too soon means our own message is relayed
        # before we are on the list, and the callback never fires.
        client.subscribe(args.topic, on_message, qos=args.qos)
        time.sleep(1)

        if args.listen:
            print("  listening. Ctrl-C to stop.\n")
            try:
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print("\n  stopping")
            return 0

        for i in range(args.repeat):
            body = f"{args.message} {i}" if args.index else args.message
            client.publish(args.topic, body, qos=args.qos, retain=args.retain)
            print(f"  Published {body!r} to {args.topic!r} on {args.broker}")
            if i < args.repeat - 1:
                time.sleep(args.interval)

        # Leaving the `with` disconnects immediately. Without this pause the
        # reply is dropped in flight and the callback never runs.
        time.sleep(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
