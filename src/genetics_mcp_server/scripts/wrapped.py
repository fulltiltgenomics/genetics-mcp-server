"""Store, list or remove a user's "GeneGenie Wrapped" year-in-review.

A stored row is what shows the front-page section to that user, so this is also how the
audience is chosen. Content is JSON in the shape of routers.wrapped.WrappedContent, read
from stdin so it never has to exist as a file in the image or the repo. Run it in the
chat-backend pod:

    kubectl exec -i deploy/chat-backend -- \
        python -m genetics_mcp_server.scripts.wrapped set someone@example.org 2026 < content.json
    kubectl exec deploy/chat-backend -- python -m genetics_mcp_server.scripts.wrapped list
    kubectl exec deploy/chat-backend -- \
        python -m genetics_mcp_server.scripts.wrapped delete someone@example.org 2026
"""

import argparse
import json
import sys

from genetics_mcp_server.db import get_chat_history_db
from genetics_mcp_server.routers.wrapped import WrappedContent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    set_cmd = sub.add_parser("set", help="store content read from stdin")
    set_cmd.add_argument("user_id")
    set_cmd.add_argument("year", type=int)
    sub.add_parser("list")
    delete_cmd = sub.add_parser("delete")
    delete_cmd.add_argument("user_id")
    delete_cmd.add_argument("year", type=int)
    args = parser.parse_args(argv)

    db = get_chat_history_db()
    if args.command == "set":
        content = WrappedContent.model_validate(json.load(sys.stdin))
        db.set_wrapped(args.user_id, args.year, content.model_dump())
        print(f"stored {args.year} for {args.user_id}")
    elif args.command == "list":
        for user_id, year, created_at in db.list_wrapped():
            print(f"{year}\t{user_id}\t{created_at}")
    elif not db.delete_wrapped(args.user_id, args.year):
        print(f"nothing stored for {args.user_id} in {args.year}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
