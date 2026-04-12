"""
This module contains an implementation of the Gptcmd LLMProvider for
Anthropic's models.
Copyright 2024 Bill Dengler
This Source Code Form is subject to the terms of the Mozilla Public
License, v. 2.0. If a copy of the MPL was not distributed with this
file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""

import dataclasses
import inspect
import itertools
import json
import sys

from collections.abc import Iterator, Sequence
from copy import deepcopy
from decimal import Decimal
from enum import auto
from types import SimpleNamespace
from typing import Any, NamedTuple, Optional, Union

import anthropic

from gptcmd.config import ConfigError
from gptcmd.llm import (
    CompletionContext,
    CompletionError,
    CompletionResponse,
    InvalidAPIParameterError,
    LLMProvider,
    LLMProviderFeature,
    LLMResponse,
)
from gptcmd.message import Image, Message, MessageRole, ToolCall
from gptcmd.tools import ProviderTool

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:
    from backports.strenum import StrEnum


class PromptCachingStrategy(StrEnum):
    AUTO = auto()
    EXPLICIT = auto()
    MANUAL = auto()


class ModelCostInfo(NamedTuple):
    prompt_scale: Decimal
    sampled_scale: Decimal
    cache_discount_factor: Decimal = Decimal("0.1")
    long_prompt_threshold: Optional[int] = None
    long_prompt_factor: Decimal = Decimal("1")
    long_sampled_factor: Decimal = Decimal("1")


class _CacheTarget(NamedTuple):
    index: int
    block_end: int
    weight: int


class _CacheSelection(NamedTuple):
    to_cache: set[int]
    request_cache_active: bool


_THINKING_TYPES = ("thinking", "redacted_thinking")
# Claude's calls of tools that Anthropic runs
_HOSTED_CALL_TYPES = ("server_tool_use", "mcp_tool_use")
# Anthropic doesn't bill for refusals in these categories if Claude hadn't
# written anything, though it still reports their tokens
_UNBILLED_REFUSALS = (None, "cyber", "cryptanalysis", "general_harms")


def _model_to_dict(value: Any) -> dict[str, Any]:
    # Claude needs some fields back even if they're null, such as the title
    # of a document that it cites
    return value.model_dump(exclude_unset=True)


def _readable(value: Any) -> Any:
    "Leave out the parts of a tool's result that only Claude can read."
    if isinstance(value, list):
        return [_readable(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {
        key: _readable(item)
        for key, item in value.items()
        if item is not None
        and not key.startswith("encrypted_")
        and not (key == "data" and value.get("type") == "base64")
    }


def _caller_id(block: dict[str, Any]) -> Optional[str]:
    "Return the ID of the code that made a tool call, if any did."
    return (block.get("caller") or {}).get("tool_id")


def _leave_out_calls(
    contents: Sequence[list[dict[str, Any]]], ids: set[str]
) -> None:
    """
    Remove tool calls, any that the code in them made, and all of their
    results from the contents of consecutive messages. Thinking after a
    removed call goes too, since it's only valid if nothing before it has
    changed.
    """
    removed = ids | {
        block["id"]
        for content in contents
        for block in content
        if "id" in block and _caller_id(block) in ids
    }
    changed = False
    for content in contents:
        kept = []
        for block in content:
            if block.get("id", block.get("tool_use_id")) in removed:
                changed = True
            elif not changed or block["type"] not in _THINKING_TYPES:
                kept.append(block)
        content[:] = kept


def _message_events(message: Any) -> Iterator[Any]:
    "Describe a whole message with the events of a streamed one."
    yield SimpleNamespace(type="message_start", message=message)
    if message.stop_reason != "refusal":
        for i, block in enumerate(message.content):
            yield SimpleNamespace(
                type="content_block_start", index=i, content_block=block
            )
            yield SimpleNamespace(type="content_block_stop", index=i)
    yield SimpleNamespace(
        type="message_delta", delta=message, usage=message.usage
    )


class AnthropicProvider(LLMProvider):
    SUPPORTED_FEATURES = (
        LLMProviderFeature.RESPONSE_STREAMING | LLMProviderFeature.TOOL_CALLING
    )
    _DEFAULT_CACHE_CONTROL: dict[str, Any] = {"type": "ephemeral"}
    _MAX_CACHE_BREAKPOINTS = 4
    _MAX_CACHE_LOOKBACK_BLOCKS = 20
    # Weight is num_blocks * 1000 + total text chars; 8000 is roughly a
    # single-block message with 7000 text characters.
    _MIN_LARGE_CACHE_MESSAGE_WEIGHT = 8000
    # The maximum number of times to continue a turn that Claude pauses
    _MAX_PAUSES = 8
    PROVIDER_TOOLS = (
        ProviderTool(
            "web_search",
            {"type": "web_search_20260318", "name": "web_search"},
            "Search the web for recent information.",
        ),
        ProviderTool(
            "web_fetch",
            {"type": "web_fetch_20260318", "name": "web_fetch"},
            "Fetch the content of web pages and PDF documents.",
        ),
    )

    def __init__(
        self,
        client,
        *args,
        prompt_caching_strategy: Union[PromptCachingStrategy, str] = (
            PromptCachingStrategy.AUTO
        ),
        **kwargs,
    ):
        self._anthropic = client
        try:
            self._prompt_caching_strategy = PromptCachingStrategy(
                prompt_caching_strategy
            )
        except ValueError as e:
            valid = ", ".join(
                strategy.value for strategy in PromptCachingStrategy
            )
            raise ConfigError(
                f"prompt_caching_strategy must be one of: {valid}"
            ) from e
        # Each available model mapped to the most tokens that it can generate
        self._models = {
            m.id: m.max_tokens for m in self._anthropic.models.list()
        }
        # Claude's calls of Anthropic's tools that have no result yet, by ID
        self._pending_calls: dict[str, ToolCall] = {}
        super().__init__(*args, **kwargs)
        self._stream = True

    @classmethod
    def from_config(cls, conf: dict):
        special_opts = (
            "model",
            "prompt_caching_strategy",
            "provider",
        )
        model = conf.get("model")
        prompt_caching_strategy = conf.get(
            "prompt_caching_strategy",
            PromptCachingStrategy.AUTO,
        )
        client_opts = {k: v for k, v in conf.items() if k not in special_opts}
        client = anthropic.Anthropic(**client_opts)
        return cls(
            client,
            model=model,
            prompt_caching_strategy=prompt_caching_strategy,
        )

    @staticmethod
    def _estimate_cost_in_cents(
        model: str,
        prompt_tokens: int,
        cache_write_tokens: dict[str, int],
        cache_read_tokens: int,
        sampled_tokens: int,
    ) -> Optional[Decimal]:
        COST_PER_PROMPT_SAMPLED: dict[str, ModelCostInfo] = {
            "claude-mythos-5-2": ModelCostInfo(
                Decimal("8") / Decimal("1000000"),
                Decimal("40") / Decimal("1000000"),
                cache_discount_factor=Decimal("0.025"),
            ),
            "claude-mythos-5-1": ModelCostInfo(
                Decimal("10") / Decimal("1000000"),
                Decimal("50") / Decimal("1000000"),
                cache_discount_factor=Decimal("0.025"),
            ),
            "claude-mythos-5": ModelCostInfo(
                Decimal("10") / Decimal("1000000"),
                Decimal("50") / Decimal("1000000"),
            ),
            "claude-fable-5-2": ModelCostInfo(
                Decimal("8") / Decimal("1000000"),
                Decimal("40") / Decimal("1000000"),
                cache_discount_factor=Decimal("0.025"),
            ),
            "claude-fable-5-1": ModelCostInfo(
                Decimal("10") / Decimal("1000000"),
                Decimal("50") / Decimal("1000000"),
                cache_discount_factor=Decimal("0.025"),
            ),
            "claude-fable-5": ModelCostInfo(
                Decimal("10") / Decimal("1000000"),
                Decimal("50") / Decimal("1000000"),
            ),
            "claude-opus-5-5": ModelCostInfo(
                Decimal("4") / Decimal("1000000"),
                Decimal("20") / Decimal("1000000"),
                cache_discount_factor=Decimal("0.05"),
            ),
            "claude-opus-5": ModelCostInfo(
                Decimal("5") / Decimal("1000000"),
                Decimal("25") / Decimal("1000000"),
            ),
            "claude-opus-4-8": ModelCostInfo(
                Decimal("5") / Decimal("1000000"),
                Decimal("25") / Decimal("1000000"),
            ),
            "claude-opus-4-7": ModelCostInfo(
                Decimal("5") / Decimal("1000000"),
                Decimal("25") / Decimal("1000000"),
            ),
            "claude-opus-4-6": ModelCostInfo(
                Decimal("5") / Decimal("1000000"),
                Decimal("25") / Decimal("1000000"),
            ),
            "claude-opus-4-5-20251101": ModelCostInfo(
                Decimal("5") / Decimal("1000000"),
                Decimal("25") / Decimal("1000000"),
            ),
            "claude-sonnet-5-5": ModelCostInfo(
                Decimal("2") / Decimal("1000000"),
                Decimal("10") / Decimal("1000000"),
                cache_discount_factor=Decimal("0.05"),
            ),
            "claude-sonnet-5": ModelCostInfo(
                Decimal("2") / Decimal("1000000"),
                Decimal("10") / Decimal("1000000"),
            ),
            "claude-sonnet-4-6": ModelCostInfo(
                Decimal("3") / Decimal("1000000"),
                Decimal("15") / Decimal("1000000"),
            ),
            "claude-sonnet-4-5-20250929": ModelCostInfo(
                Decimal("3") / Decimal("1000000"),
                Decimal("15") / Decimal("1000000"),
            ),
            "claude-haiku-5-5": ModelCostInfo(
                Decimal("0.1") / Decimal("1000000"),
                Decimal("0.5") / Decimal("1000000"),
                long_prompt_threshold=100000,
                long_prompt_factor=Decimal("5"),
                long_sampled_factor=Decimal("5"),
            ),
            "claude-haiku-4-5-20251001": ModelCostInfo(
                Decimal("1") / Decimal("1000000"),
                Decimal("5") / Decimal("1000000"),
            ),
            "claude-opus-4-1-20250805": ModelCostInfo(
                Decimal("15") / Decimal("1000000"),
                Decimal("75") / Decimal("1000000"),
            ),
            "claude-sonnet-4-20250514": ModelCostInfo(
                Decimal("3") / Decimal("1000000"),
                Decimal("15") / Decimal("1000000"),
            ),
            "claude-3-7-sonnet-20250219": ModelCostInfo(
                Decimal("3") / Decimal("1000000"),
                Decimal("15") / Decimal("1000000"),
            ),
            "claude-3-5-sonnet-20241022": ModelCostInfo(
                Decimal("3") / Decimal("1000000"),
                Decimal("15") / Decimal("1000000"),
            ),
            "claude-3-5-haiku-20241022": ModelCostInfo(
                Decimal("1") / Decimal("1000000"),
                Decimal("5") / Decimal("1000000"),
            ),
            "claude-opus-4-20250514": ModelCostInfo(
                Decimal("15") / Decimal("1000000"),
                Decimal("75") / Decimal("1000000"),
            ),
            "claude-3-opus-20240229": ModelCostInfo(
                Decimal("15") / Decimal("1000000"),
                Decimal("75") / Decimal("1000000"),
            ),
            "claude-3-sonnet-20240229": ModelCostInfo(
                Decimal("3") / Decimal("1000000"),
                Decimal("15") / Decimal("1000000"),
            ),
            "claude-3-haiku-20240307": ModelCostInfo(
                Decimal("0.25") / Decimal("1000000"),
                Decimal("1.25") / Decimal("1000000"),
            ),
        }

        CACHE_WRITE_MULTIPLIERS: dict[str, Decimal] = {
            "5m": Decimal("1.25"),
            "1h": Decimal("2"),
        }
        info = COST_PER_PROMPT_SAMPLED.get(model)
        if info is None:
            return None

        # Cached input counts towards the long-context pricing tier.
        total_input_tokens = prompt_tokens + cache_read_tokens
        total_input_tokens += sum(cache_write_tokens.values())
        long_context = (
            info.long_prompt_threshold is not None
            and total_input_tokens > info.long_prompt_threshold
        )
        prompt_scale = info.prompt_scale
        sampled_scale = info.sampled_scale
        if long_context:
            prompt_scale *= info.long_prompt_factor
            sampled_scale *= info.long_sampled_factor
        cache_write_cost = Decimal("0")
        for ttl, tokens in cache_write_tokens.items():
            if tokens == 0:
                continue
            multiplier = CACHE_WRITE_MULTIPLIERS.get(ttl)
            if multiplier is None:
                return None
            cache_write_cost += Decimal(tokens) * prompt_scale * multiplier
        cache_read_scale = prompt_scale * info.cache_discount_factor

        return (
            Decimal(prompt_tokens) * prompt_scale
            + cache_write_cost
            + Decimal(cache_read_tokens) * cache_read_scale
            + Decimal(sampled_tokens) * sampled_scale
        ) * Decimal("100")

    def _max_tokens_cap(self, model: str) -> int:
        """Return the model-specific hard limit, else 4096."""
        api_limit = self._models.get(model) if self._models else None
        if api_limit:
            return api_limit

        # This fallback table will be removed in 3.0.0.
        by_model = {
            "claude-mythos-5-2": 128000,
            "claude-mythos-5-1": 128000,
            "claude-mythos-5": 128000,
            "claude-fable-5-2": 128000,
            "claude-fable-5-1": 128000,
            "claude-fable-5": 128000,
            "claude-opus-5-5": 128000,
            "claude-opus-5": 128000,
            "claude-opus-4-8": 128000,
            "claude-opus-4-7": 128000,
            "claude-opus-4-6": 128000,
            "claude-opus-4-5-20251101": 64000,
            "claude-opus-4-1-20250805": 32000,
            "claude-opus-4-20250514": 32000,
            "claude-sonnet-5-5": 128000,
            "claude-sonnet-5": 128000,
            "claude-sonnet-4-6": 64000,
            "claude-sonnet-4-5-20250929": 64000,
            "claude-sonnet-4-20250514": 64000,
            "claude-3-7-sonnet-20250219": 64000,
            "claude-3-5-sonnet-20241022": 8192,
            "claude-3-5-sonnet-20240620": 8192,
            "claude-haiku-5-5": 128000,
            "claude-haiku-4-5-20251001": 64000,
            "claude-3-5-haiku-20241022": 8192,
        }
        return by_model.get(model, 4096)

    @staticmethod
    def _collapse_content(
        content1: Any, content2: Any
    ) -> list[dict[str, Any]]:
        if isinstance(content1, str):
            content1 = [{"type": "text", "text": content1}]
        if isinstance(content2, str):
            content2 = [{"type": "text", "text": content2}]
        if not isinstance(content1, list) or not isinstance(content2, list):
            raise CompletionError("Unexpected Anthropic content types")
        return deepcopy(content1) + deepcopy(content2)

    @staticmethod
    def _message_weight(content: Sequence[dict[str, Any]]) -> int:
        total_text_length = sum(
            len(block.get("text", ""))
            for block in content
            if block.get("type") == "text"
        )
        return len(content) * 1000 + total_text_length

    def _should_cache_system(
        self,
        system_text: str,
        force_cache_system: Optional[bool],
        always_cache: set[int],
    ) -> bool:
        if not system_text:
            return False

        if force_cache_system is not None:
            return bool(force_cache_system)

        return (
            self._prompt_caching_strategy != PromptCachingStrategy.MANUAL
            and len(always_cache) < self._MAX_CACHE_BREAKPOINTS
        )

    @classmethod
    def _select_spaced_targets(
        cls,
        candidates: Sequence[_CacheTarget],
        slots: int,
        reserved_positions: Sequence[int],
    ) -> list[_CacheTarget]:
        """Choose up to ``slots`` evenly spaced targets. Pure."""
        if slots <= 0 or not candidates:
            return []
        reserved = list(reserved_positions)
        ordered = sorted(candidates, key=lambda t: t.block_end)
        usable_slots = min(slots, len(ordered))
        start_block = ordered[0].block_end
        end_block = ordered[-1].block_end
        # Half the API's 20-block cache lookback keeps explicit markers
        # spaced enough that each lookup has room to find earlier entries.
        min_gap = cls._MAX_CACHE_LOOKBACK_BLOCKS // 2
        selected: list[_CacheTarget] = []
        selected_indices: set[int] = set()
        for step in range(1, usable_slots + 1):
            target_block = start_block + (
                (end_block - start_block) * step / (usable_slots + 1)
            )
            available = [t for t in ordered if t.index not in selected_indices]
            if not available:
                break
            chosen = min(
                available,
                key=lambda t: (
                    int(
                        min(
                            (abs(t.block_end - pos) for pos in reserved),
                            default=min_gap,
                        )
                        < min_gap
                    ),
                    abs(t.block_end - target_block),
                    -t.weight,
                    t.block_end,
                ),
            )
            selected.append(chosen)
            selected_indices.add(chosen.index)
            reserved.append(chosen.block_end)
        return selected

    def _select_default_cache_targets(
        self,
        anthropic_messages: Sequence[dict[str, Any]],
        system_text: str,
        always_cache: set[int],
        never_cache: set[int],
        should_cache_system: bool,
        *,
        force_request_cache: bool = False,
        prefix_block_count: int = 0,
    ) -> _CacheSelection:
        """Select automatic explicit and request-level cache breakpoints.

        Block numbering is 1-indexed across tools, then system, then
        messages. The automatic request-level breakpoint consumes one of the
        four cache slots when active. Explicit slots go first to forced
        metadata breakpoints and the system block, then to one large message,
        then to evenly spaced stable-region messages kept at least ten blocks
        from existing breakpoints where possible. When request-level caching
        is active or the last message is cached by the metadata field,
        prefer candidates whose block_end falls before the final 20-block
        cache lookback window.
        """
        targets: list[_CacheTarget] = []
        next_block_start = prefix_block_count + (2 if system_text else 1)
        for i, msg in enumerate(anthropic_messages):
            block_count = len(msg["content"])
            if block_count <= 0:
                continue
            block_end = next_block_start + block_count - 1
            targets.append(
                _CacheTarget(
                    index=i,
                    block_end=block_end,
                    weight=self._message_weight(msg["content"]),
                )
            )
            next_block_start = block_end + 1

        total_blocks = next_block_start - 1
        mandatory_breakpoints = len(always_cache) + int(should_cache_system)
        tail_always_cache = bool(targets) and targets[-1].index in always_cache
        tail_never_cache = (
            bool(targets)
            and targets[-1].index in never_cache
            and targets[-1].index not in always_cache
        )
        auto_cache_enabled = (
            self._prompt_caching_strategy == PromptCachingStrategy.AUTO
        )
        request_cache_active = force_request_cache or (
            auto_cache_enabled
            and total_blocks > 0
            and mandatory_breakpoints < self._MAX_CACHE_BREAKPOINTS
            and not tail_always_cache
            and not tail_never_cache
        )
        explicit_budget = self._MAX_CACHE_BREAKPOINTS - int(
            request_cache_active
        )
        free_explicit_slots = max(
            explicit_budget - mandatory_breakpoints,
            0,
        )

        reserved_positions: list[int] = []
        if should_cache_system:
            reserved_positions.append(prefix_block_count + 1)

        target_lookup = {target.index: target for target in targets}
        reserved_positions.extend(
            target_lookup[i].block_end
            for i in sorted(always_cache)
            if i in target_lookup
        )

        auto_to_cache: set[int] = set()
        eligible = [
            target
            for target in targets
            if target.index not in always_cache
            and target.index not in never_cache
        ]
        eligible_indices = {target.index for target in eligible}
        tail_target = targets[-1] if targets else None
        explicit_tail_target = next(
            (
                target
                for target in reversed(targets)
                if target.index in eligible_indices
                and anthropic_messages[target.index]["role"]
                == MessageRole.USER
            ),
            None,
        )
        should_cache_tail_explicitly = (
            self._prompt_caching_strategy == PromptCachingStrategy.EXPLICIT
            and free_explicit_slots > 0
            and explicit_tail_target is not None
            and (
                not request_cache_active or explicit_tail_target != tail_target
            )
        )
        if should_cache_tail_explicitly:
            auto_to_cache.add(explicit_tail_target.index)
            reserved_positions.append(explicit_tail_target.block_end)
            free_explicit_slots -= 1
        explicit_candidates = [
            target
            for target in eligible
            if (
                target != tail_target
                or (
                    not should_cache_tail_explicitly
                    and not request_cache_active
                )
            )
        ]

        auto_explicit_cache_enabled = (
            self._prompt_caching_strategy != PromptCachingStrategy.MANUAL
        )
        if (
            auto_explicit_cache_enabled
            and free_explicit_slots > 0
            and explicit_candidates
        ):
            remaining_slots = free_explicit_slots
            large_message_candidates = [
                target
                for target in explicit_candidates
                if (
                    target.index not in auto_to_cache
                    and target.weight >= self._MIN_LARGE_CACHE_MESSAGE_WEIGHT
                )
            ]

            if large_message_candidates:
                large_message = min(
                    large_message_candidates,
                    key=lambda target: (
                        -target.weight,
                        target.block_end,
                    ),
                )
                auto_to_cache.add(large_message.index)
                reserved_positions.append(large_message.block_end)
                remaining_slots -= 1

            if remaining_slots > 0:
                preferred_candidates = [
                    target
                    for target in explicit_candidates
                    if target.index not in auto_to_cache
                ]
                if request_cache_active or tail_always_cache:
                    tail_start = max(
                        1,
                        total_blocks - self._MAX_CACHE_LOOKBACK_BLOCKS + 1,
                    )
                    preferred_candidates = [
                        target
                        for target in preferred_candidates
                        if target.block_end < tail_start
                    ]
                    if not preferred_candidates:
                        preferred_candidates = [
                            target
                            for target in explicit_candidates
                            if target.index not in auto_to_cache
                        ]

                selected = self._select_spaced_targets(
                    preferred_candidates,
                    remaining_slots,
                    reserved_positions,
                )
                auto_to_cache.update(target.index for target in selected)
                reserved_positions.extend(
                    target.block_end for target in selected
                )
                remaining_slots -= len(selected)

            remaining_candidates = [
                target
                for target in explicit_candidates
                if target.index not in auto_to_cache
            ]
            if remaining_slots > 0 and remaining_candidates:
                selected = self._select_spaced_targets(
                    remaining_candidates,
                    remaining_slots,
                    reserved_positions,
                )
                auto_to_cache.update(target.index for target in selected)
                reserved_positions.extend(
                    target.block_end for target in selected
                )
                remaining_slots -= len(selected)

        return _CacheSelection(
            to_cache=always_cache | auto_to_cache,
            request_cache_active=request_cache_active,
        )

    @staticmethod
    def _apply_message_cache_control(
        anthropic_messages: Sequence[dict[str, Any]],
        to_cache: set[int],
        cache_control: dict[str, Any],
    ) -> None:
        for idx in to_cache:
            msg = anthropic_messages[idx]
            block = next(
                (
                    b
                    for b in reversed(msg["content"])
                    if b["type"] not in _THINKING_TYPES
                ),
                None,
            )
            if block is not None:
                block["cache_control"] = cache_control.copy()

    @classmethod
    def _build_system_blocks(
        cls,
        system_text: str,
        should_cache_system: bool,
        cache_control: Optional[dict[str, Any]] = None,
    ) -> Optional[list[dict[str, Any]]]:
        if not system_text:
            return None
        system_block = {"type": "text", "text": system_text}
        if should_cache_system:
            if cache_control is None:
                cache_control = cls._DEFAULT_CACHE_CONTROL
            system_block["cache_control"] = cache_control.copy()
        return [system_block]

    @staticmethod
    def _cache_write_tokens_by_ttl(
        usage: Any,
        fallback_ttl: str = "5m",
        earlier: Optional[dict[str, int]] = None,
    ) -> Optional[dict[str, int]]:
        cache_write = usage.cache_creation_input_tokens
        if cache_write == 0:
            return {}
        cache_creation = getattr(usage, "cache_creation", None)
        if cache_creation is not None:
            fields = (
                cache_creation
                if isinstance(cache_creation, dict)
                else cache_creation.model_dump()
            )
            res: dict[str, int] = {}
            complete = True
            prefix = "ephemeral_"
            suffix = "_input_tokens"
            for name, tokens in fields.items():
                if not name.startswith(prefix) or not name.endswith(suffix):
                    continue
                if tokens is None:
                    complete = False
                    continue
                ttl = name.removeprefix(prefix).removesuffix(suffix)
                res[ttl] = tokens
            if res and complete:
                return res

        if cache_write is None:
            return None
        # A streamed reply ends with only a total, which includes what had
        # already been written when it started
        res = dict(earlier or {})
        later = cache_write - sum(res.values())
        res[fallback_ttl] = res.get(fallback_ttl, 0) + later
        return res

    @classmethod
    def _extract_usage(
        cls,
        resp: Any,
        fallback_cache_write_ttl: str = "5m",
        earlier_cache_writes: Optional[dict[str, int]] = None,
    ) -> tuple[
        Optional[int], Optional[dict[str, int]], Optional[int], Optional[int]
    ]:
        usage = resp.usage
        if usage is None:
            return (None, None, None, None)
        return (
            usage.input_tokens,
            cls._cache_write_tokens_by_ttl(
                usage,
                fallback_cache_write_ttl,
                earlier_cache_writes,
            ),
            usage.cache_read_input_tokens,
            usage.output_tokens,
        )

    @staticmethod
    def _clamp(val, bottom, top):
        return max(min(val, top), bottom)

    @classmethod
    def _append_message(
        cls,
        messages: list[dict[str, Any]],
        rendered_message: dict[str, Any],
    ) -> int:
        if messages and messages[-1]["role"] == rendered_message["role"]:
            messages[-1]["content"] = cls._collapse_content(
                messages[-1]["content"],
                rendered_message["content"],
            )
            return len(messages) - 1
        messages.append(rendered_message)
        return len(messages) - 1

    @classmethod
    def _summarize_usage(
        cls, model: str, usage: Sequence[Any]
    ) -> tuple[Optional[int], Optional[int], Optional[Decimal]]:
        """
        Return the prompt tokens, sampled tokens, and cost of a request, as
        far as they can be told from its usage (see _extract_usage).
        """
        input_tokens, cache_write, cache_read, output_tokens = usage
        if input_tokens is None:
            return (None, output_tokens, None)
        cost_in_cents = None
        if None not in (cache_write, cache_read, output_tokens):
            cost_in_cents = cls._estimate_cost_in_cents(
                model=model,
                prompt_tokens=input_tokens,
                cache_write_tokens=cache_write,
                cache_read_tokens=cache_read,
                sampled_tokens=output_tokens,
            )
        prompt_tokens = input_tokens + sum((cache_write or {}).values())
        return (prompt_tokens, output_tokens, cost_in_cents)

    @staticmethod
    def _raise_refusal_error(stop_details: Any) -> None:
        raise CompletionError(
            getattr(stop_details, "explanation", None)
            or "Anthropic refused the request"
        )

    @staticmethod
    def _incomplete_error(
        stop_reason: Optional[str], block_types: list[str]
    ) -> Optional[str]:
        "Describe why a response can't be used as Claude left it, if so."
        if stop_reason == "pause_turn":
            return (
                "Claude paused this response too many times. To let it"
                " continue, try sending the thread again from here."
            )
        if stop_reason in ("tool_use", "end_turn") or not block_types:
            # A request that only fills the prompt cache gets an empty
            # response, so that isn't a mistake
            return None
        if "tool_use" in block_types or block_types[-1] in _HOSTED_CALL_TYPES:
            return "Response was cut off during a tool call"
        if block_types[-1] != "text" and stop_reason != "stop_sequence":
            reason = f" ({stop_reason})" if stop_reason else ""
            return f"Response was cut off before Claude could answer{reason}"
        return None

    def _message_content_to_anthropic(
        self, msg: Message
    ) -> list[dict[str, Any]]:
        blocks = msg.metadata.get("anthropic_content_blocks")
        if blocks is not None and msg.role == MessageRole.ASSISTANT:
            # The message may have been edited, so send its text as it is now.
            # Text that's still the same stays where Claude wrote it, since
            # later thinking is only valid if nothing before it has changed.
            text = msg.content
            content = []
            # Where any new text goes: in place of what it replaces, or else
            # at the end, before any calls that are still to run
            place = 0
            replaced = False
            for block in deepcopy(blocks):
                if block["type"] == "text":
                    replaced = not text.startswith(block["text"])
                    if replaced:
                        place = len(content)
                        continue
                    text = text.removeprefix(block["text"])
                content.append(block)
                if not (replaced or block["type"].endswith("tool_use")):
                    place = len(content)
            if text.strip():
                last = content[place - 1] if place else {}
                if last.get("type") == "text" and not last.get("citations"):
                    # Some models can continue from the end of their own text,
                    # so don't split it
                    last["text"] += text
                else:
                    content.insert(place, {"type": "text", "text": text})
            calls = {call.id: call for call in msg.tool_calls}
            unfinished = {
                b["id"]
                for b in content
                if b["type"] == "tool_use" and b["id"] not in calls
            }
            if "anthropic_container" not in msg.metadata:
                # Code that has called tools can only run in its container,
                # which a response that was cut short doesn't name
                callers = {
                    _caller_id(b)
                    for b in content
                    if b["type"] in _HOSTED_CALL_TYPES
                }
                answered = {b.get("tool_use_id") for b in content}
                unfinished |= callers - answered - {None}
            _leave_out_calls([content], unfinished)
            for block in content:
                if block["type"] == "tool_use":
                    block["input"] = calls[block["id"]].arguments
        else:
            content = []
            # How versions before 3.0.0 saved Claude's thinking
            if (
                "anthropic_thinking_text" in msg.metadata
                and "anthropic_thinking_signature" in msg.metadata
            ):
                content.append(
                    {
                        "type": "thinking",
                        "signature": msg.metadata[
                            "anthropic_thinking_signature"
                        ],
                        "thinking": msg.metadata["anthropic_thinking_text"],
                    }
                )
            content.append({"type": "text", "text": msg.content})
            content.extend(
                {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": call.arguments,
                }
                for call in msg.tool_calls
            )
        content.extend(self.format_attachment(a) for a in msg.attachments)
        return content

    def _messages_to_anthropic(
        self, msg: Message, call_numbers: Iterator[int]
    ) -> list[dict[str, Any]]:
        res = []
        for step in (*msg.steps, msg):
            # Claude's own content blocks hold the results of the tools
            # that Anthropic ran
            native = "anthropic_content_blocks" in step.metadata
            if not native:
                # Claude is particular about the IDs of tool calls, so number
                # those that another provider's model made
                step = dataclasses.replace(
                    step,
                    tool_calls=[
                        dataclasses.replace(
                            call, id=f"gptcmd_{next(call_numbers)}"
                        )
                        for call in step.tool_calls
                    ],
                )
            res.append(
                {
                    "role": step.role,
                    "content": self._message_content_to_anthropic(step),
                }
            )
            # Claude doesn't accept a failed call without an explanation
            results = [
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": (
                        call.result or ("Tool failed" if call.is_error else "")
                    ),
                    "is_error": call.is_error,
                }
                for call in step.tool_calls
                if not (native and call.hosted)
            ]
            if results:
                res.append({"role": MessageRole.USER, "content": results})
        return res

    def _collect_request_messages(
        self, messages: Sequence[Message]
    ) -> tuple[
        list[dict[str, Any]],
        str,
        Optional[bool],
        set[int],
        set[int],
    ]:
        # Each message with the Anthropic messages that represent it
        rendered: list[tuple[Message, list[dict[str, Any]]]] = []
        system_text = ""
        force_cache_system = None
        call_numbers = itertools.count(1)

        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                if msg.attachments:
                    raise CompletionError(
                        "Attachments on system messages aren't supported"
                    )
                if system_text:
                    system_text += "\n\n" + msg.content
                else:
                    system_text = msg.content

                val = msg.metadata.get("anthropic_cache_breakpoint")
                if val is True:
                    force_cache_system = True
                elif val is False and force_cache_system is not True:
                    force_cache_system = False
                continue

            rendered.append(
                (msg, self._messages_to_anthropic(msg, call_numbers))
            )

        # Claude gives the result of a tool that Anthropic ran alongside one
        # of ours in a later response of the same turn. Once the turn is over,
        # it refuses the call if its result never arrived, along with anything
        # that the code in such a call had called itself.
        to_send = [message for _, span in rendered for message in span]
        answered = {
            block.get("tool_use_id")
            for message in to_send
            for block in message["content"]
        }
        turns = [
            [message["content"] for _, span in turn for message in span]
            for _, turn in itertools.groupby(
                rendered, key=lambda item: item[0].role
            )
        ]
        if rendered and rendered[-1][0].role == MessageRole.ASSISTANT:
            # Claude is still in the middle of this one
            turns.pop()
        for turn in turns:
            _leave_out_calls(
                turn,
                {
                    block["id"]
                    for content in turn
                    for block in content
                    if block["type"] in _HOSTED_CALL_TYPES
                    and block["id"] not in answered
                },
            )

        next_role = None
        for message in reversed(to_send):
            content = message["content"]
            # Claude doesn't accept blank text. It can think again after
            # calling a tool that Anthropic runs, though, and that thinking
            # is only valid if nothing before it has changed, so what Claude
            # wrote before such a call is left alone.
            start = max(
                (
                    i
                    for i, block in enumerate(content)
                    if block["type"] in _HOSTED_CALL_TYPES
                ),
                default=0,
            )
            content[start:] = [
                block
                for block in content[start:]
                if block["type"] != "text" or block["text"].strip()
            ]
            if next_role != MessageRole.USER:
                # Claude can't continue from its thinking alone, so whatever
                # it wrote next, it wrote without this
                while content and content[-1]["type"] in _THINKING_TYPES:
                    content.pop()
            if content:
                next_role = message["role"]

        anthropic_messages: list[dict[str, Any]] = []
        always_cache: set[int] = set()
        never_cache: set[int] = set()
        for msg, span in rendered:
            targets = []
            for message in span:
                if message["content"]:
                    targets.append(
                        self._append_message(anthropic_messages, message)
                    )
            if not targets:
                continue

            # Claude rejects consecutive messages with the same role, so
            # metadata needs to follow the rendered span rather than the
            # original message index.
            val = msg.metadata.get("anthropic_cache_breakpoint")
            if val is True:
                always_cache.add(targets[-1])
            elif val is False:
                never_cache.update(targets)
        return (
            anthropic_messages,
            system_text,
            force_cache_system,
            always_cache,
            never_cache,
        )

    def complete(
        self,
        messages: Sequence[Message],
        *,
        context: Optional[CompletionContext] = None,
    ) -> LLMResponse:
        return CompletionResponse(
            self._generate, messages, self.active_tools, context
        )

    def _generate(self, messages: Sequence[Message]) -> LLMResponse:
        return ClaudeResponse(self, messages)

    def _send_request(self, messages: Sequence[Message]) -> tuple[Any, str]:
        """
        Return the API's reply to these messages (a stream of events or a
        whole message), and how long cache writes last if it doesn't say.
        """
        # System messages are sent separately, so one at the end doesn't
        # mean that Claude's turn is over
        messages = sorted(
            messages, key=lambda msg: msg.role != MessageRole.SYSTEM
        )
        api_params = self.api_params.copy()
        user_cache_control = api_params.pop("cache_control", None)
        kwargs = {
            "model": self.model,
            "stream": self.stream,
            **api_params,
        }
        kwargs.setdefault("max_tokens", self._max_tokens_cap(self.model))
        (
            kwargs["messages"],
            system_text,
            force_cache_system,
            always_cache,
            never_cache,
        ) = self._collect_request_messages(messages)

        tools = [
            (
                tool.data
                if isinstance(tool, ProviderTool)
                else {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
            )
            for tool in self.active_tools.values()
        ]
        if tools:
            kwargs["tools"] = [*kwargs.get("tools", ()), *tools]
        tool_choice = kwargs.get("tool_choice")
        if (
            messages
            and messages[-1].tool_calls
            and isinstance(tool_choice, dict)
            and tool_choice.get("type") in ("any", "tool")
        ):
            # Claude has called a tool this turn. If it had to call one in
            # each of its replies, it would never finish.
            kwargs["tool_choice"] = {
                k: v for k, v in tool_choice.items() if k != "name"
            } | {"type": "auto"}

        should_cache_system = self._should_cache_system(
            system_text,
            force_cache_system,
            always_cache,
        )
        extra_body = kwargs.get("extra_body")
        extra_body_cache_control = None
        if isinstance(extra_body, dict):
            extra_body_cache_control = extra_body.get("cache_control")
        user_top_level_cache = extra_body_cache_control is not None

        explicit_breakpoints = len(always_cache) + int(should_cache_system)
        if (
            user_top_level_cache
            and explicit_breakpoints >= self._MAX_CACHE_BREAKPOINTS
        ):
            raise CompletionError(
                "Anthropic does not allow a request-level cache_control "
                f"together with {self._MAX_CACHE_BREAKPOINTS} explicit "
                "cache breakpoints; remove cache_control from extra_body "
                "or unset anthropic_cache_breakpoint metadata on a "
                "message."
            )
        if explicit_breakpoints > self._MAX_CACHE_BREAKPOINTS:
            raise CompletionError(
                f"Anthropic supports at most {self._MAX_CACHE_BREAKPOINTS}"
                " explicit cache breakpoints"
            )
        tools = kwargs.get("tools")
        if isinstance(tools, (list, tuple)):
            tool_block_count = len(tools)
        else:
            tool_block_count = 0
        cache_selection = self._select_default_cache_targets(
            kwargs["messages"],
            system_text,
            always_cache,
            never_cache,
            should_cache_system,
            force_request_cache=user_top_level_cache,
            prefix_block_count=tool_block_count,
        )
        to_cache = cache_selection.to_cache
        request_cache_active = cache_selection.request_cache_active

        effective_cache_control = self._DEFAULT_CACHE_CONTROL.copy()
        if user_cache_control is not None:
            effective_cache_control.update(user_cache_control)
        if extra_body_cache_control is not None:
            effective_cache_control.update(extra_body_cache_control)
        # One shared cache_control guarantees one TTL per request. This avoids
        # the API's 400 when the last explicit breakpoint TTL differs from
        # the automatic request-level TTL, and sidesteps the rule that longer
        # TTL breakpoints must precede shorter-TTL breakpoints.
        self._apply_message_cache_control(
            kwargs["messages"], to_cache, effective_cache_control
        )

        system = self._build_system_blocks(
            system_text,
            should_cache_system,
            effective_cache_control if should_cache_system else None,
        )
        if system is not None:
            kwargs["system"] = system

        if request_cache_active:
            kwargs["extra_body"] = (kwargs.get("extra_body") or {}) | {
                "cache_control": effective_cache_control.copy()
            }

        # The code that Claude runs, as it does to search the web, keeps its
        # state in a container for the rest of a turn
        turn = itertools.takewhile(
            lambda msg: msg.role == MessageRole.ASSISTANT, reversed(messages)
        )
        container = next(
            (
                step.metadata["anthropic_container"]
                for msg in turn
                for step in (msg, *reversed(msg.steps))
                if "anthropic_container" in step.metadata
            ),
            None,
        )
        if container:
            extra_body = kwargs.get("extra_body") or {}
            setting = extra_body.get("container", kwargs.get("container"))
            if isinstance(setting, dict):
                container = setting | {"id": container}
            kwargs["extra_body"] = extra_body | {"container": container}

        fallback_cache_write_ttl = effective_cache_control.get("ttl", "5m")
        if not isinstance(fallback_cache_write_ttl, str):
            fallback_cache_write_ttl = "unknown"

        try:
            reply = self._anthropic.messages.create(**kwargs)
        except anthropic.APIError as e:
            raise CompletionError(str(e)) from e
        return (reply, fallback_cache_write_ttl)

    def get_best_model(self):
        return "claude-opus-5-5"

    @property
    def valid_models(self):
        return self._models.keys() | {
            # Some model aliases aren't included in the API-provided list.
            # Include these manually.
            "claude-3-7-sonnet-latest",
            "claude-3-5-sonnet-latest",
            "claude-3-5-haiku-latest",
            "claude-3-opus-latest",
        }

    def validate_api_params(self, params):
        special_opts = frozenset(
            ("model", "messages", "stream", "system", "tools")
        )
        valid_opts = (
            frozenset(
                inspect.signature(
                    self._anthropic.messages.create
                ).parameters.keys()
            )
            - special_opts
        )
        clamped = {"temperature": (0, 1)}

        for opt in params:
            if opt not in valid_opts:
                raise InvalidAPIParameterError(f"Unknown parameter {opt}")
            if opt == "cache_control":
                if params[opt] is None:
                    continue
                if not isinstance(params[opt], dict):
                    raise InvalidAPIParameterError(
                        "cache_control must be a dict"
                    )
            elif opt == "max_tokens":
                hi = self._max_tokens_cap(self.model)
                params[opt] = self.__class__._clamp(params[opt], 0, hi)
            elif opt == "extra_body":
                extra_body = params[opt]
                if extra_body is None:
                    continue
                if not isinstance(extra_body, dict):
                    raise InvalidAPIParameterError("extra_body must be a dict")
                extra_body_cache_control = extra_body.get("cache_control")
                if extra_body_cache_control is None:
                    continue
                if not isinstance(extra_body_cache_control, dict):
                    raise InvalidAPIParameterError(
                        "extra_body cache_control must be a dict"
                    )
            elif opt in clamped:
                params[opt] = self.__class__._clamp(params[opt], *clamped[opt])
        return params


class ClaudeResponse(LLMResponse):
    """
    Claude's response to a sequence of messages. Claude can pause a long
    turn, such as one with many web searches, so the rest of it is requested
    as this response is iterated.
    """

    def __init__(
        self, provider: AnthropicProvider, messages: Sequence[Message]
    ):
        super().__init__(Message(content="", role=""))
        self._provider = provider
        self._messages = messages
        self._closed = False
        self._model: str = ""
        self._stop_reason: Optional[str] = None
        # The latest counts for this request (see _extract_usage), each of
        # which Claude reports as a running total
        self._usage: Sequence[Any] = (None,) * 4
        # The prompt tokens, sampled tokens, and cost of earlier requests
        self._spent: tuple[Any, ...] = (0, 0, 0)
        # The type of each content block that Claude has started
        self._block_types: list[str] = []
        # The content blocks to send back to Claude
        self._blocks: list[dict[str, Any]] = []
        # Claude's tool calls. Those of our tools are added to the message
        # once Claude finishes its turn, so they don't run if it's cut short.
        self._tool_calls: list[ToolCall] = []
        self._reply, self._cache_write_ttl = provider._send_request(messages)

    def __iter__(self):
        yield from self._read_reply()
        for _ in range(self._provider._MAX_PAUSES):
            if self._closed or self._stop_reason != "pause_turn":
                break
            # Claude paused a long turn, which it continues when it's sent
            # what it has written so far
            self._reply, self._cache_write_ttl = self._provider._send_request(
                [*self._messages, self.message]
            )
            self._spent = (
                self.prompt_tokens,
                self.sampled_tokens,
                self.cost_in_cents,
            )
            yield from self._read_reply()
        if self._closed:
            return
        error = self._provider._incomplete_error(
            self._stop_reason, self._block_types
        )
        if error:
            yield ""
            raise CompletionError(error)
        self.message.tool_calls = self._tool_calls

    def _events(self) -> Iterator[Any]:
        "Yield the events of the latest reply."
        if not isinstance(self._reply, anthropic.Stream):
            yield from _message_events(self._reply)
            return
        try:
            yield from self._reply
        except Exception as e:
            # If the connection is lost, SDKs before 2.17 raise an error from
            # the HTTP library that they use
            raise CompletionError(str(e) or repr(e)) from e

    def _read_reply(self) -> Iterator[str]:
        "Add the latest reply to this response, yielding its text."
        self._stop_reason = None
        # The blocks that haven't ended yet
        blocks: dict[int, dict[str, Any]] = {}
        for event in self._events():
            if self._closed:
                # Perhaps while this reply was being requested
                return
            if event.type == "message_start":
                self._model = event.message.model
                self.message.role = event.message.role
                self._update_container(event.message)
                self._update_usage(event.message, ended=False)
            elif event.type == "message_delta":
                # There can be more than one of these, and only one of them
                # might have a stop reason
                self._stop_reason = event.delta.stop_reason or (
                    self._stop_reason
                )
                self._update_container(event.delta)
                self._update_usage(event, ended=True)
                if self._stop_reason == "refusal":
                    details = event.delta.stop_details
                    category = getattr(details, "category", None)
                    if self._usage[-1] == 0 and category in _UNBILLED_REFUSALS:
                        self.cost_in_cents = self._spent[-1]
                    self._provider._raise_refusal_error(details)
            elif event.type == "content_block_start":
                block = blocks[event.index] = _model_to_dict(
                    event.content_block
                )
                self._block_types.append(block["type"])
                if block["type"] == "text":
                    # Text is kept even if it's cut short
                    self._blocks.append(block)
                    if block.setdefault("text", ""):
                        self.message.content += block["text"]
                        yield block["text"]
            elif event.type == "content_block_delta":
                block = blocks[event.index]
                delta = event.delta
                if delta.type == "text_delta":
                    block["text"] += delta.text
                    self.message.content += delta.text
                    yield delta.text
                elif delta.type == "thinking_delta":
                    # Redacted thinking has no text, but its deltas can say
                    # how long it is
                    if block["type"] == "thinking":
                        block["thinking"] = (
                            block.get("thinking", "") + delta.thinking
                        )
                elif delta.type == "signature_delta":
                    block["signature"] = (
                        block.get("signature", "") + delta.signature
                    )
                elif delta.type == "input_json_delta":
                    if not isinstance(block.get("input"), str):
                        # A tool call's arguments are streamed as text
                        block["input"] = ""
                    block["input"] += delta.partial_json
                elif delta.type == "citations_delta":
                    block["citations"] = [
                        *(block.get("citations") or ()),
                        _model_to_dict(delta.citation),
                    ]
            elif event.type == "content_block_stop" and event.index in blocks:
                self._end_block(blocks.pop(event.index))
        if self._stop_reason:
            # In case the server didn't say that these had ended
            for block in blocks.values():
                self._end_block(block)

    def _update_container(self, source: Any) -> None:
        if source.container:
            self.message.metadata["anthropic_container"] = source.container.id

    def _update_usage(self, source: Any, ended: bool) -> None:
        ttl = self._cache_write_ttl
        if ended and any(
            t.endswith("_tool_result") for t in self._block_types
        ):
            # Anthropic caches the results of server-side tools for five
            # minutes, however long the rest of the request is cached
            ttl = "5m"
        latest = self._provider._extract_usage(
            source, ttl, self._usage[1] if ended else None
        )
        if ended:
            # Claude might not repeat the counts that it started with
            latest = [
                old if new is None else new
                for old, new in zip(self._usage, latest)
            ]
            used = self._provider._summarize_usage(self._model, latest)
        else:
            # What a reply costs isn't known until it ends
            used = (None, None, None)
        self._usage = latest
        self.prompt_tokens, self.sampled_tokens, self.cost_in_cents = (
            None if None in vals else sum(vals)
            for vals in zip(self._spent, used)
        )

    def _end_block(self, block: dict[str, Any]) -> None:
        "Add a content block that Claude has finished writing to the message."
        metadata = self.message.metadata
        if block["type"] == "thinking" and block.get("thinking"):
            key = "anthropic_thinking_text"
            metadata[key] = metadata.get(key, "") + block["thinking"]
        elif block["type"] in ("tool_use", *_HOSTED_CALL_TYPES):
            hosted = block["type"] in _HOSTED_CALL_TYPES
            if isinstance(block.setdefault("input", {}), str):
                call = ToolCall.from_json(
                    block["id"], block["name"], block["input"], hosted
                )
                block["input"] = call.arguments
            else:
                call = ToolCall(
                    block["id"], block["name"], block["input"], hosted
                )
            self._tool_calls.append(call)
            if hosted:
                self.message.tool_calls.append(call)
                self._provider._pending_calls[call.id] = call
        elif "tool_use_id" in block:
            # The result of a tool that Anthropic ran. When Claude calls one
            # alongside one of ours, its result comes at the start of
            # Claude's next response.
            content = block.get("content")
            call = self._provider._pending_calls.pop(
                block["tool_use_id"], None
            )
            if call:
                call.result = json.dumps(_readable(content))
                call.is_error = block.get("is_error", False) or (
                    isinstance(content, dict)
                    and content["type"].endswith("error")
                )

        if block["type"] != "text":
            self._blocks.append(block)
        if (
            len(self._blocks) > 1
            or block["type"] != "text"
            or block.get("citations")
        ):
            # Claude needs these blocks back as it wrote them
            metadata["anthropic_content_blocks"] = self._blocks

    def close(self) -> None:
        self._closed = True
        if isinstance(self._reply, anthropic.Stream):
            self._reply.close()


@AnthropicProvider.register_attachment_formatter(Image)
def format_image_for_claude(img):
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": img.mimetype,
            "data": img.b64,
        },
    }
