"""CLI entrypoint for launching the A&P Eyewear Video Builder server."""

from __future__ import annotations

import os
import uvicorn


def main() -> None:
    host = os.environ.get("EYB_HOST", "127.0.0.1")
    port = int(os.environ.get("EYB_PORT", "8080"))
    uvicorn.run("eyewear_video_builder.api.app:create_app", factory=True, host=host, port=port)


if __name__ == "__main__":
    main()
