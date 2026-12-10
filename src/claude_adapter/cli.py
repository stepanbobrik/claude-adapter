import argparse
import logging

import uvicorn

from .config import load_config
from .main import create_app


def main():
    parser = argparse.ArgumentParser(description="Local Claude Code LLM adapter")
    parser.add_argument("--config", required=True)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    logging.basicConfig(level=getattr(logging, config.logging.level.upper(), logging.INFO))
    uvicorn.run(create_app(config), host=args.host or config.server.host, port=args.port or config.server.port,
                access_log=False, log_level=config.logging.level.lower())
