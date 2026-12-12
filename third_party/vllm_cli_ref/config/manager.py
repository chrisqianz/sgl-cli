#!/usr/bin/env python3
"""
Configuration manager for vLLM CLI.

Handles configuration file management and validation using
the new validation framework.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..errors import ConfigurationError
from ..validation import create_compatibility_validator, create_vllm_validation_registry
from .persistence import PersistenceManager
from .profiles import ProfileManager
from .schemas import SchemaManager
from .shortcuts import ShortcutManager

logger = logging.getLogger(__name__)


class ConfigManager:
    """
    Enhanced configuration manager with comprehensive validation support.

    This class manages configuration files, profiles, and validation using
    the new validation framework. It provides a clean API for configuration
    operations while ensuring data integrity through comprehensive validation.

    Attributes:
        config_dir: Directory for configuration files
        validation_registry: Registry of validation rules
        compatibility_validator: Validator for parameter combinations
    """

    def __init__(self):
        # Paths for configuration files
        self.config_dir = Path.home() / ".config" / "vllm-cli"
        self.config_file = self.config_dir / "config.yaml"

        # Ensure config directory exists
        self.config_dir.mkdir(parents=True, exist_ok=True)

        # Initialize sub-managers
        self.schema_manager = SchemaManager()
        self.profile_manager = ProfileManager(self.config_dir)
        self.persistence_manager = PersistenceManager()
        self.shortcut_manager = ShortcutManager(self.config_dir)

        # Initialize validation system
        self.validation_registry = create_vllm_validation_registry()
        self.compatibility_validator = create_compatibility_validator(
            self.validation_registry
        )

        # Load main configuration
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """Load main configuration file (legacy YAML support)."""
        return self.persistence_manager.load_yaml_file(self.config_file)

    def _save_config(self) -> None:
        """Save main configuration file."""
        self.persistence_manager.save_yaml_file(self.config_file, self.config)

    def get_argument_info(self, arg_name: str) -> Optional[Dict[str, Any]]:
        """Get detailed information about a specific argument."""
        return self.schema_manager.get_argument_info(arg_name)

    def get_arguments_by_category(self, category: str) -> List[Dict[str, Any]]:
        """Get all arguments belonging to a specific category."""
        return self.schema_manager.get_arguments_by_category(category)

    def get_category_info(self, category: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific category."""
        return self.schema_manager.get_category_info(category)

    def get_ordered_categories(self) -> List[Tuple[str, Dict[str, Any]]]:
        """Get categories ordered by their display order."""
        return self.schema_manager.get_ordered_categories()

    def get_all_profiles(self) -> Dict[str, Dict[str, Any]]:
        """Get all profiles (default and user-created)."""
        return self.profile_manager.get_all_profiles()

    @staticmethod
    def _migrate_config(config: Dict[str, Any]) -> Dict[str, Any]:
        """Migrate legacy config keys to new format."""
        # Migrate "device" (comma-separated string) to "device_ids" (list)
        if "device" in config and "device_ids" not in config:
            device_str = str(config["device"])
            try:
                config["device_ids"] = [
                    int(v.strip()) for v in device_str.split(",") if v.strip()
                ]
            except ValueError:
                config["device_ids"] = [
                    v.strip() for v in device_str.split(",") if v.strip()
                ]
            # Remove old key to avoid warnings
            del config["device"]
        return config

    def get_profile(self, name: str) -> Optional[Dict[str, Any]]:
        """Get a specific profile by name with dynamic defaults applied."""
        profile = self.profile_manager.get_profile(name)
        if profile and "config" in profile:
            # Apply dynamic defaults to the profile configuration
            profile["config"] = self.profile_manager.apply_dynamic_defaults(
                profile["config"]
            )
            # Migrate legacy keys
            profile["config"] = self._migrate_config(profile["config"])
        return profile

    def save_user_profile(self, name: str, profile: Dict[str, Any]) -> bool:
        """Save or update a user profile with validation."""
        # Validate profile configuration if present
        if "config" in profile:
            is_valid, errors = self.validate_config(profile["config"])
            if not is_valid:
                from ..errors import ProfileError

                raise ProfileError(
                    f"Profile configuration validation failed: {'; '.join(errors)}",
                    profile_name=name,
                    error_code="PROFILE_CONFIG_INVALID",
                )

        return self.profile_manager.save_user_profile(name, profile)

    def delete_user_profile(self, name: str) -> bool:
        """Delete a user profile."""
        return self.profile_manager.delete_user_profile(name)

    @property
    def default_profiles(self) -> Dict[str, Any]:
        """Get default profiles."""
        return self.profile_manager.default_profiles

    @property
    def user_profiles(self) -> Dict[str, Any]:
        """Get user profiles."""
        return self.profile_manager.user_profiles

    def validate_config(self, config: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validate a configuration using the new validation framework.

        This method uses the comprehensive validation system to check
        configuration values, types, ranges, and dependencies.

        Args:
            config: Configuration dictionary to validate

        Returns:
            Tuple of (is_valid, list_of_error_messages)

        Raises:
            ConfigurationError: If validation system fails
        """
        try:
            # Use new validation system
            result = self.validation_registry.validate_config(config)

            # Convert validation errors to string messages for backward compatibility
            error_messages = result.get_error_messages()

            # Add warnings if any
            if result.warnings:
                for warning in result.warnings:
                    logger.warning(f"Configuration warning: {warning}")

            return result.is_valid(), error_messages

        except Exception as e:
            logger.error(f"Error during configuration validation: {e}")
            raise ConfigurationError(
                f"Validation system error: {e}", error_code="VALIDATION_SYSTEM_ERROR"
            ) from e

    def validate_argument_combination(
        self, config: Dict[str, Any]
    ) -> Tuple[bool, List[str]]:
        """
        Validate that argument combinations are compatible using the new compatibility validator.

        Args:
            config: Configuration dictionary to check for compatibility

        Returns:
            Tuple of (is_valid, list_of_warnings_or_errors)
        """
        try:
            issues = self.compatibility_validator.validate_compatibility(config)

            warnings = []
            errors = []

            for issue in issues:
                message = issue["message"]
                if issue["severity"] == "error":
                    errors.append(message)
                else:
                    warnings.append(message)

            # Log warnings
            for warning in warnings:
                logger.warning(f"Configuration compatibility warning: {warning}")

            # Return all issues as warnings for backward compatibility
            # (errors are treated as warnings in the legacy interface)
            all_issues = errors + warnings

            return len(errors) == 0, all_issues

        except Exception as e:
            logger.error(f"Error during compatibility validation: {e}")
            return False, [f"Compatibility validation error: {e}"]

    # Arguments such as --speculative-config are parsed on the vLLM side with
    # json.loads (arg_utils.py: optional_type(json.loads)) even though the local
    # schema declares them as "string". When a value is stored as a string that
    # carries literal shell quotes (e.g. pasted '{"method": ...}' into the edit
    # prompt, or hand-edited into user_profiles.json), forwarding it verbatim
    # makes vLLM's argparse reject it with
    # "Value '...' cannot be converted to <function loads>".
    # _normalize_json_arg repairs those values so the emitted argv is JSON.
    _JSON_QUOTE_CHARS = "\"'"

    def _normalize_json_arg(self, arg_name: str, value: Any) -> str:
        """Return a CLI-safe string for a scalar arg that may hold JSON.

        A value that looks like JSON (optionally wrapped in one layer of
        literal single/double quotes) is re-serialized with json.dumps so the
        argument always reaches vLLM as parseable JSON. Anything that is not
        valid JSON is forwarded unchanged so vLLM remains the authority on
        genuinely malformed input.
        """
        text = str(value)
        candidate = text.strip()
        if (
            len(candidate) >= 2
            and candidate[0] == candidate[-1]
            and candidate[0] in self._JSON_QUOTE_CHARS
        ):
            candidate = candidate[1:-1].strip()
        if not candidate.startswith(("{", "[")):
            return text
        try:
            parsed = json.loads(candidate)
        except ValueError:
            # Same shell-stripped-quotes repair the importer applies, so profiles
            # created by older versions still start (e.g. {method:dspark,n:7}).
            from .command_import import CommandImporter

            fixed = CommandImporter._fixup_json(candidate)
            try:
                parsed = json.loads(fixed) if fixed != candidate else None
            except ValueError:
                parsed = None
            if parsed is None:
                logger.warning(
                    f"Argument {arg_name} looks like JSON but is not parseable; "
                    f"forwarding verbatim"
                )
                return text
            logger.warning(
                f"Repaired non-standard JSON for {arg_name} at launch: "
                f"{candidate[:60]!r} -> {json.dumps(parsed, ensure_ascii=False)[:80]}"
            )
            return json.dumps(parsed, separators=(",", ":"))
        if isinstance(value, str) and candidate == text:
            # Already a clean JSON string - keep the user's exact text.
            return text
        return json.dumps(parsed, separators=(",", ":"))

    def build_cli_args(self, config: Dict[str, Any]) -> List[str]:
        """
        Build command-line arguments from a configuration dictionary.

        Only includes arguments that are explicitly set in the config.
        Handles special cases like LoRA modules.
        """
        args = []

        # Special handling for model (positional argument)
        # Check if this is a GGUF/Ollama configuration
        if (
            isinstance(config.get("model"), dict)
            and "quantization" in config["model"]
            and config["model"]["quantization"] == "gguf"
        ):
            # Extract GGUF model config
            gguf_config = config["model"]
            model_path = gguf_config.get("model", "unknown")
            args.extend(["serve", model_path])

            # Set quantization to gguf
            config["quantization"] = "gguf"

            # Add served-model-name if provided (for Ollama models)
            if "served_model_name" in gguf_config:
                config["served_model_name"] = gguf_config["served_model_name"]
                logger.info(
                    f"Configuring GGUF model: {model_path} as {gguf_config['served_model_name']}"
                )
            else:
                logger.info(f"Configuring GGUF model: {model_path}")

        # Check if this is a LoRA configuration
        elif (
            isinstance(config.get("model"), dict) and "lora_modules" in config["model"]
        ):
            # Extract base model and LoRA config
            lora_config = config["model"]
            base_model = lora_config.get("model", "unknown")
            args.extend(["serve", base_model])

            # Enable LoRA support when modules are present
            args.append("--enable-lora")

            # Track maximum rank for all LoRA modules
            max_rank = 16  # Default minimum

            # Add LoRA modules
            for lora in lora_config.get("lora_modules", []):
                lora_path = lora.get("path", "")
                if lora_path:
                    # vLLM expects --lora-modules with name=path format
                    lora_name = lora.get("name", "adapter")
                    args.extend(["--lora-modules", f"{lora_name}={lora_path}"])

                    # Track maximum rank
                    lora_rank = lora.get("rank", 16)
                    max_rank = max(max_rank, lora_rank)

            # Add max-lora-rank parameter
            args.extend(["--max-lora-rank", str(max_rank)])

        elif "model" in config:
            args.extend(["serve", config["model"]])

        # Handle lora_modules if present as a string (from CLI)
        if "lora_modules" in config and config["lora_modules"]:
            # Enable LoRA support
            if "--enable-lora" not in args:
                args.append("--enable-lora")

            # Parse and add LoRA modules
            lora_modules_str = config["lora_modules"]
            if isinstance(lora_modules_str, str):
                # Split by space and add each module
                for module in lora_modules_str.split():
                    args.extend(["--lora-modules", module])

                # Add max-lora-rank if not already added
                # Use a safe default of 64 which should cover most LoRA adapters
                if "--max-lora-rank" not in args:
                    # Check if max_lora_rank is explicitly set in config
                    if "max_lora_rank" not in config:
                        args.extend(["--max-lora-rank", "64"])

        for arg_name, value in config.items():
            # Skip special keys and None values
            if (
                arg_name in ["model", "name", "description", "icon", "lora_modules"]
                or value is None
            ):
                continue

            arg_info = self.schema_manager.get_argument_info(arg_name)
            if not arg_info:
                logger.warning(f"Unknown argument in config: {arg_name}")
                continue

            cli_flag = arg_info.get("cli_flag")
            if not cli_flag:
                continue

            arg_type = arg_info.get("type")

            if arg_type == "boolean":
                if value:  # Only add flag if True
                    args.append(cli_flag)
            elif arg_type in ["integer", "float", "string", "choice"]:
                # If value is a dict (e.g., speculative_config stored as dict in profile),
                # serialize to JSON string for CLI
                if isinstance(value, dict):
                    args.extend([cli_flag, json.dumps(value)])
                else:
                    args.extend([cli_flag, self._normalize_json_arg(arg_name, value)])
            elif arg_type == "list":
                if isinstance(value, list):
                    args.extend([cli_flag, ",".join(str(v) for v in value)])
                elif isinstance(value, str):
                    args.extend([cli_flag, self._normalize_json_arg(arg_name, value)])
            elif arg_type == "dict":
                if isinstance(value, dict):
                    args.extend([cli_flag, json.dumps(value)])
                elif isinstance(value, str):
                    args.extend([cli_flag, self._normalize_json_arg(arg_name, value)])
            else:
                logger.warning(f"Unknown argument type for {arg_name}: {arg_type}")

        return args

    def export_profile(self, profile_name: str, filepath: Path) -> bool:
        """Export a profile to a JSON file."""
        return self.profile_manager.export_profile(profile_name, filepath)

    def import_profile(self, filepath: Path, new_name: Optional[str] = None) -> bool:
        """Import a profile from a JSON file with comprehensive validation."""
        return self.profile_manager.import_profile(
            filepath, new_name, self.validate_config
        )

    def get_last_config(self) -> Optional[Dict[str, Any]]:
        """Get the last used server configuration."""
        return self.config.get("last_config")

    def save_last_config(self, config: Dict[str, Any]) -> None:
        """Save the last used server configuration."""
        self.config["last_config"] = config
        self._save_config()

    def get_recent_models(self, limit: int = 5) -> List[str]:
        """Get recently used models."""
        return self.config.get("recent_models", [])[:limit]

    def add_recent_model(self, model: str) -> None:
        """Add a model to recent models list."""
        recent = self.config.get("recent_models", [])
        if model in recent:
            recent.remove(model)
        recent.insert(0, model)
        self.config["recent_models"] = recent[:10]  # Keep only last 10
        self._save_config()

    def clear_cache(self) -> None:
        """Clear cached data."""
        cache_file = self.config_dir / "cache.json"
        if cache_file.exists():
            cache_file.unlink()
        self.config.pop("last_config", None)
        self.config.pop("recent_models", None)
        self._save_config()
        logger.info("Cache cleared")

    def get_server_defaults(self) -> Dict[str, Any]:
        """Get default server settings."""
        return self.config.get(
            "server_defaults",
            {
                "default_port": 8000,
                "auto_restart": False,
                "log_level": "info",
                "cleanup_on_exit": True,  # Default to cleaning up servers on exit
            },
        )

    def save_server_defaults(self, defaults: Dict[str, Any]) -> None:
        """Save default server settings."""
        self.config["server_defaults"] = defaults
        self._save_config()

    def get_ui_preferences(self) -> Dict[str, Any]:
        """Get UI preferences including progress bar style and log display settings."""
        return self.config.get(
            "ui_preferences",
            {
                "progress_bar_style": "blocks",  # Default style
                "show_gpu_in_monitor": True,
                "log_lines_startup": 50,  # Number of log lines to show during startup
                "log_lines_monitor": 50,  # Number of log lines to show in server monitor
                "startup_refresh_rate": 4.0,  # Hz for startup log refresh
                "monitor_refresh_rate": 1.0,  # Hz for monitor log refresh
            },
        )

    def save_ui_preferences(self, preferences: Dict[str, Any]) -> None:
        """Save UI preferences."""
        self.config["ui_preferences"] = preferences
        self._save_config()

    # Shortcut management methods
    def get_all_shortcuts(self) -> Dict[str, Dict[str, Any]]:
        """Get all shortcuts."""
        return self.shortcut_manager.get_all_shortcuts()

    def get_shortcut(self, name: str) -> Optional[Dict[str, Any]]:
        """Get a specific shortcut by name."""
        return self.shortcut_manager.get_shortcut(name)

    def save_shortcut(self, name: str, shortcut_data: Dict[str, Any]) -> bool:
        """Save or update a shortcut."""
        return self.shortcut_manager.save_shortcut(name, shortcut_data)

    def delete_shortcut(self, name: str) -> bool:
        """Delete a shortcut."""
        return self.shortcut_manager.delete_shortcut(name)

    def list_shortcuts(self) -> List[Dict[str, Any]]:
        """List all shortcuts with summary information."""
        return self.shortcut_manager.list_shortcuts()

    def get_recent_shortcuts(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Get recently used shortcuts."""
        return self.shortcut_manager.get_recent_shortcuts(limit)

    # Language management methods
    def get_language(self) -> Optional[str]:
        """
        Get the current language setting.
        
        Returns:
            Language code ('en' or 'zh') or None if not set
        """
        return self.config.get("language")
    
    def set_language(self, lang_code: str) -> None:
        """
        Set the language preference.
        
        Args:
            lang_code: Language code to set ('en' or 'zh')
        """
        self.config["language"] = lang_code
        self.config["language_set"] = True
        self._save_config()
        logger.info(f"Language set to {lang_code}")
    
    def is_language_set(self) -> bool:
        """
        Check if user has explicitly set a language preference.
        
        Returns:
            True if language has been set by user, False otherwise
        """
        return self.config.get("language_set", False)
