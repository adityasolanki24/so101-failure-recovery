"""Connect to Alloy Storage and upload a single SO-101 episode folder."""
import argparse
from getpass import getpass
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import keyring
from alloy import sql, storage


VAULT_SERVICE = "physical-ai-hackathon/alloy"
VAULT_ACCOUNT = "storage"
DEFAULT_ENDPOINT = "https://data.usealloy.ai"


def credentials():
    if os.getenv("ALLOY_API_KEY"):
        return {"api_key": os.environ["ALLOY_API_KEY"],
                "base_url": os.getenv("ALLOY_DATA_URL") or DEFAULT_ENDPOINT}
    entry = keyring.get_password(VAULT_SERVICE, VAULT_ACCOUNT)
    if not entry:
        raise SystemExit("Run the login command or set ALLOY_API_KEY and ALLOY_DATA_URL.")
    return json.loads(entry)


def check(config):
    # One authenticated list request also works with an empty Storage workspace.
    with storage.connect(**config) as store:
        store.list_files(prefix="uploads/", max_keys=1)
    print("Storage access verified.")
    with sql.connect(**config) as db:
        if db.fetchval("SELECT 1") != 1:
            raise SystemExit("Unexpected result from the Alloy SQL check.")
    print("Hosted SQL access verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("login", help="Verify and save the API key in your OS credential store")
    commands.add_parser("check", help="Test Storage and SQL with two read-only requests")
    upload = commands.add_parser("upload", help="Upload one MCAP episode and its sidecars")
    upload.add_argument("folder", type=Path)
    upload.add_argument("--path", required=True, help="Storage folder, e.g. so101/student/run-001")
    args = parser.parse_args()

    if args.command == "login":
        endpoint = input(f"Alloy data API URL [{DEFAULT_ENDPOINT}]: ").strip() or DEFAULT_ENDPOINT
        url = urlsplit(endpoint)
        if url.scheme != "https" or not url.hostname or url.username or url.password:
            parser.error("Enter the HTTPS data API URL supplied by Alloy.")
        key = getpass("Paste the Alloy Storage API key (hidden): ").strip()
        if not key:
            parser.error("An API key is required.")
        config = {"base_url": endpoint, "api_key": key}
        check(config)
        keyring.set_password(VAULT_SERVICE, VAULT_ACCOUNT, json.dumps(config))
        print("Saved verified credentials in your OS credential store.")
    elif args.command == "check":
        check(credentials())
    else:
        if not args.folder.is_dir() or not any(args.folder.rglob("*.mcap")):
            parser.error("Select an episode folder containing an MCAP recording.")
        with storage.connect(**credentials()) as store:
            result = store.upload_folder(args.folder, path=args.path, overwrite=False)
        print(f"Uploaded {len(result.files)} files to {result.prefix}")


if __name__ == "__main__":
    main()
