#!/usr/bin/env python3
"""
Command line argument parser for vLLM CLI.

Defines the argument parser structure and command definitions
for the vLLM CLI interface.
"""

import argparse
import logging
import re

logger = logging.getLogger(__name__)


def parse_model_length(value: str):
    """
    Parse model length value that supports formats like:
    - "1M" -> 1000000
    - "100K" -> 100000
    - "1K" -> 1000
    - Plain integers

    Args:
        value: String value to parse (e.g., "1M", "100K", "1000")

    Returns:
        Integer value or None if empty/None

    Raises:
        argparse.ArgumentTypeError: If value cannot be parsed
    """
    if value is None or value == "":
        return None

    # Check for None string
    if value.lower() == "none":
        return None

    # Pattern to match formats like "1M", "100K", "1K"
    pattern = r"^(\d+)([MKmk])?$"
    match = re.match(pattern, value)

    if match:
        number = int(match.group(1))
        suffix = match.group(2)

        if suffix:
            suffix = suffix.upper()
            if suffix == "M":
                return number * 1000000
            elif suffix == "K":
                return number * 1000

        return number

    # Try plain integer
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid model length: {value}. Use formats like 1M, 100K, or plain integers."
        )


def create_parser() -> argparse.ArgumentParser:
    """
    Create the main argument parser for vLLM CLI.

    Sets up the main parser with all subcommands and their arguments.

    Returns:
        Configured ArgumentParser instance
    """
    parser = argparse.ArgumentParser(
        prog="vllm-cli",
        description="vLLM CLI - Convenient LLM serving tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  vllm-cli                                      # Interactive mode
  vllm-cli serve MODEL --profile standard       # Serve with profile
  vllm-cli serve MODEL --quantization awq       # Serve with AWQ quantization
  vllm-cli serve MODEL --extra-args "--seed 42" # With custom vLLM args
  vllm-cli info                                 # System information
  vllm-cli models                               # List available models
  vllm-cli status                               # Show active servers""",
    )

    # Global options
    from .. import __version__

    parser.add_argument(
        "--version", action="version", version=f"vLLM CLI {__version__}"
    )

    # Create subparsers for commands
    subparsers = parser.add_subparsers(
        dest="command",
        help="Available commands",
        metavar="{serve,proxy,info,models,shortcuts,status,stop,dirs,recipes,import}",
    )

    # Add individual command parsers
    _add_serve_parser(subparsers)
    _add_proxy_parser(subparsers)
    _add_info_parser(subparsers)
    _add_models_parser(subparsers)
    _add_shortcuts_parser(subparsers)
    _add_status_parser(subparsers)
    _add_stop_parser(subparsers)
    _add_dirs_parser(subparsers)
    _add_recipes_parser(subparsers)
    _add_import_parser(subparsers)

    return parser


def _add_serve_parser(subparsers) -> None:
    """Add the 'serve' subcommand parser."""
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start a vLLM server",
        description="Start a vLLM server with the specified model and configuration",
    )

    # Model argument (required unless using --shortcut)
    serve_parser.add_argument(
        "model",
        nargs="?",
        help="Model name or path to serve (not needed with --shortcut)",
    )

    # Configuration options
    serve_parser.add_argument(
        "--profile",
        help="Configuration profile to use (e.g., standard, performance, memory-optimized)",
    )

    serve_parser.add_argument(
        "--port", type=int, default=8000, help="Port to serve on (default: 8000)"
    )

    serve_parser.add_argument(
        "--host", default="localhost", help="Host to bind to (default: localhost)"
    )

    # vLLM-specific options
    serve_parser.add_argument(
        "--quantization",
        choices=[
            "awq",
            "awq_marlin",
            "auto-round",
            "bitsandbytes",
            "bitblas",
            "gguf",
            "gptq",
            "gptq_marlin",
            "fp8",
            "fbgemm_fp8",
            "compressed-tensors",
            "experts_int8",
            "modelopt_fp4",
            "modelopt_mxfp8",
            "humming",
        ],
        help="Quantization method to use",
    )

    serve_parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        help="Tensor parallel size for multi-GPU serving (auto-detected if not specified)",
    )

    serve_parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="GPU memory utilization (0.0-1.0, default: 0.9)",
    )

    # GPU selection
    serve_parser.add_argument(
        "--device",
        help="GPU device IDs to use (e.g., '0' or '0,1,2' for multiple GPUs)",
    )

    serve_parser.add_argument(
        "--max-model-len",
        type=parse_model_length,
        help="Maximum model sequence length (supports 1M, 100K format)",
    )

    serve_parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
        help="Model data type (default: auto)",
    )

    # LoRA adapter options
    serve_parser.add_argument(
        "--lora",
        action="append",
        help="LoRA adapter to load (can specify multiple times). Format: name=path or just path",
    )

    serve_parser.add_argument(
        "--enable-lora",
        action="store_true",
        help="Enable LoRA adapter support (auto-enabled if --lora is used)",
    )

    # Authentication options
    serve_parser.add_argument(
        "--hf-token",
        help="HuggingFace token for accessing gated models (can also set via Settings menu)",
    )

    # Advanced options
    serve_parser.add_argument(
        "--extra-args",
        help='Additional vLLM arguments as string (e.g., "--seed 42 --temperature 0.8")',
    )

    serve_parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start in interactive configuration mode",
    )

    serve_parser.add_argument(
        "--save-profile", help="Save current configuration as a profile with this name"
    )

    serve_parser.add_argument(
        "--shortcut", help="Use a saved shortcut configuration by name"
    )

    serve_parser.add_argument(
        "--save-shortcut",
        help="Save current configuration as a shortcut with this name",
    )


def _add_info_parser(subparsers) -> None:
    """Add the 'info' subcommand parser."""
    info_parser = subparsers.add_parser(
        "info",
        help="Show system information",
        description="Display system information including GPU status, memory, and software versions",
    )

    info_parser.add_argument(
        "--json", action="store_true", help="Output in JSON format"
    )


def _add_shortcuts_parser(subparsers) -> None:
    """Add the 'shortcuts' subcommand parser."""
    shortcuts_parser = subparsers.add_parser(
        "shortcuts",
        help="List and manage shortcuts",
        description="List all saved shortcuts (model + profile combinations)",
    )

    shortcuts_parser.add_argument("--delete", help="Delete a shortcut by name")

    shortcuts_parser.add_argument("--export", help="Export a shortcut to a JSON file")

    shortcuts_parser.add_argument(
        "--import", dest="import_file", help="Import a shortcut from a JSON file"
    )


def _add_models_parser(subparsers) -> None:
    """Add the 'models' subcommand parser."""
    models_parser = subparsers.add_parser(
        "models",
        help="List available models",
        description="List all available models that can be served",
    )

    models_parser.add_argument(
        "--search", help="Search for models matching the given pattern"
    )

    models_parser.add_argument(
        "--details", action="store_true", help="Show detailed model information"
    )

    models_parser.add_argument(
        "--json", action="store_true", help="Output in JSON format"
    )


def _add_status_parser(subparsers) -> None:
    """Add the 'status' subcommand parser."""
    status_parser = subparsers.add_parser(
        "status",
        help="Show active servers",
        description="Display status of all running vLLM servers",
    )

    status_parser.add_argument(
        "--json", action="store_true", help="Output in JSON format"
    )

    status_parser.add_argument(
        "--monitor", action="store_true", help="Continuously monitor server status"
    )


def _add_stop_parser(subparsers) -> None:
    """Add the 'stop' subcommand parser."""
    stop_parser = subparsers.add_parser(
        "stop", help="Stop a vLLM server", description="Stop one or more vLLM servers"
    )

    # Make model and options mutually exclusive
    stop_group = stop_parser.add_mutually_exclusive_group(required=True)

    stop_group.add_argument(
        "model", nargs="?", help="Model name or port number of server to stop"
    )

    stop_group.add_argument(
        "--all", action="store_true", help="Stop all running servers"
    )

    stop_group.add_argument(
        "--port", type=int, help="Stop server running on specific port"
    )


def _add_proxy_parser(subparsers) -> None:
    """Add the 'proxy' subcommand parser."""
    proxy_parser = subparsers.add_parser(
        "proxy",
        help="Manage multi-model proxy server",
        description="Start and manage a proxy server for serving multiple models",
    )

    # Create subcommands for proxy operations
    proxy_subparsers = proxy_parser.add_subparsers(
        dest="proxy_command",
        help="Proxy management commands",
        metavar="{start,stop,status,add,remove,config}",
    )

    # Start proxy
    start_parser = proxy_subparsers.add_parser(
        "start",
        help="Start the proxy server",
        description="Start the proxy server with configured models",
    )
    start_parser.add_argument(
        "--config",
        help="Path to proxy configuration file (YAML or JSON)",
    )
    start_parser.add_argument(
        "--interactive",
        action="store_true",
        help="Configure proxy interactively",
    )
    start_parser.add_argument(
        "--host",
        default=None,
        help="Proxy server host (default: 0.0.0.0)",
    )
    start_parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Proxy server port (default: 8000)",
    )
    start_parser.add_argument(
        "--auto-allocate",
        action="store_true",
        help="Automatically allocate GPUs to models",
    )

    # Stop proxy
    proxy_subparsers.add_parser(
        "stop",
        help="Stop the proxy server",
        description="Stop the proxy server and all model servers",
    )

    # Proxy status
    status_parser = proxy_subparsers.add_parser(
        "status",
        help="Show proxy server status",
        description="Display status of proxy server and all models",
    )
    status_parser.add_argument(
        "--json",
        action="store_true",
        help="Output in JSON format",
    )
    status_parser.add_argument(
        "--proxy-host",
        help="Proxy server host (default: auto-detect or localhost)",
    )
    status_parser.add_argument(
        "--proxy-port",
        type=int,
        help="Proxy server port (default: auto-detect or 8000)",
    )

    # Add model to proxy
    add_parser = proxy_subparsers.add_parser(
        "add",
        help="Add a model to running proxy",
        description="Add a new model to the running proxy server",
    )
    add_parser.add_argument(
        "name",
        help="Name for the model (used in API requests)",
    )
    add_parser.add_argument(
        "model_path",
        help="Model path or HuggingFace ID",
    )
    add_parser.add_argument(
        "--gpu",
        type=int,
        action="append",
        help="GPU ID to use (can specify multiple)",
    )
    add_parser.add_argument(
        "--port",
        type=int,
        help="Port for the vLLM server",
    )
    add_parser.add_argument(
        "--profile",
        help="vLLM CLI profile to use",
    )
    add_parser.add_argument(
        "--proxy-host",
        help="Proxy server host (default: auto-detect or localhost)",
    )
    add_parser.add_argument(
        "--proxy-port",
        type=int,
        help="Proxy server port (default: auto-detect or 8000)",
    )

    # Remove model from proxy
    remove_parser = proxy_subparsers.add_parser(
        "remove",
        help="Remove a model from proxy",
        description="Remove a model from the running proxy server",
    )
    remove_parser.add_argument(
        "name",
        help="Name of the model to remove",
    )
    remove_parser.add_argument(
        "--proxy-host",
        help="Proxy server host (default: auto-detect or localhost)",
    )
    remove_parser.add_argument(
        "--proxy-port",
        type=int,
        help="Proxy server port (default: auto-detect or 8000)",
    )

    # Proxy configuration
    config_parser = proxy_subparsers.add_parser(
        "config",
        help="Manage proxy configuration",
        description="Create, edit, or export proxy configuration",
    )
    config_parser.add_argument(
        "--create",
        help="Create example configuration file",
    )
    config_parser.add_argument(
        "--edit",
        action="store_true",
        help="Edit proxy configuration interactively",
    )
    config_parser.add_argument(
        "--export",
        help="Export current configuration to file",
    )


def _add_dirs_parser(subparsers) -> None:
    """Add the 'dirs' subcommand parser for directory management."""
    dirs_parser = subparsers.add_parser(
        "dirs",
        help="Manage model directories",
        description="Manage directories for model and LoRA adapter scanning",
    )

    # Create subcommands for directory operations
    dirs_subparsers = dirs_parser.add_subparsers(
        dest="dirs_command",
        help="Directory management commands",
        metavar="{add,remove,list}",
    )

    # Add directory
    add_parser = dirs_subparsers.add_parser(
        "add",
        help="Add a directory for model/LoRA scanning",
        description="Add a new directory to scan for models and LoRA adapters",
    )
    add_parser.add_argument("path", help="Path to directory to add")
    add_parser.add_argument(
        "--type",
        choices=["huggingface", "custom", "lora", "auto"],
        default="auto",
        help="Type of directory (default: auto-detect)",
    )

    # Remove directory
    remove_parser = dirs_subparsers.add_parser(
        "remove",
        help="Remove a directory from scanning",
        description="Remove a directory from model/LoRA scanning",
    )
    remove_parser.add_argument("path", help="Path to directory to remove")

    # List directories
    dirs_subparsers.add_parser(
        "list",
        help="List all configured directories",
        description="Show all directories configured for model/LoRA scanning",
    )


def parse_args(args=None) -> argparse.Namespace:
    """
    Parse command line arguments.

    Args:
        args: Optional list of arguments (uses sys.argv if None)

    Returns:
        Parsed arguments namespace
    """
    parser = create_parser()
    return parser.parse_args(args)


def _add_recipes_parser(subparsers) -> None:
    """Add the 'recipes' subcommand parser."""
    recipes_parser = subparsers.add_parser(
        "recipes",
        help="Manage official vLLM recipes",
        description="Sync and import official vLLM recipe configurations as profiles",
    )

    recipes_parser.add_argument(
        "--list",
        action="store_true",
        help="List available recipes from vLLM official repository",
    )

    recipes_parser.add_argument(
        "--sync",
        action="store_true",
        help="Sync and import selected recipes as profiles",
    )

    recipes_parser.add_argument(
        "--import",
        dest="import_recipe",
        help="Import a specific recipe by ID",
    )

    recipes_parser.add_argument(
        "--sync-args",
        action="store_true",
        help="Sync CLI arguments from vLLM GitHub source",
    )

    recipes_parser.add_argument(
        "--sync-parsers",
        action="store_true",
        help="Sync reasoning_parser and tool_call_parser choices from vLLM GitHub source",
    )

    recipes_parser.add_argument(
        "--apply-args",
        action="store_true",
        help="Apply synced CLI arguments to local schema (use with --sync-args)",
    )

    recipes_parser.add_argument(
        "--clean-deprecated",
        action="store_true",
        help="Remove all deprecated arguments from the schema",
    )

    recipes_parser.add_argument(
        "--apply-parsers",
        action="store_true",
        help="Apply synced parsers to local schema (use with --sync-parsers)",
    )


def _add_import_parser(subparsers) -> None:
    """Add the import command parser."""
    import_parser = subparsers.add_parser(
        "import",
        help="Import a vllm serve command as a profile",
        description="Parse a raw vllm serve command line and convert it to a profile configuration",
    )

    import_parser.add_argument(
        "raw_command",
        type=str,
        nargs="?",
        help="Raw vllm serve command to import (e.g., 'vllm serve model --flag value')",
    )

    import_parser.add_argument(
        "--name",
        type=str,
        help="Profile name (auto-generated from model if not provided)",
    )

    import_parser.add_argument(
        "--description",
        type=str,
        help="Profile description",
    )

    import_parser.add_argument(
        "--preview",
        action="store_true",
        help="Show preview of parsed configuration without saving",
    )

    import_parser.add_argument(
        "--file",
        type=str,
        help="Read command from a file instead of command line argument",
    )

    import_parser.add_argument(
        "--stdin",
        action="store_true",
        help="Read command from standard input (echo 'vllm serve ...' | vllm-cli import --stdin)",
    )
