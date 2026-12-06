"""Constrained decoding engine integrated with Pydantic models."""

import json
from typing import Any, Dict, List

from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from src.models import FunctionCallOutput, FunctionDefinition, ParamValue


class ConstrainedDecoder:
    """Constrained decoding engine for 42 Call Me Maybe."""

    def __init__(self, functions_def_path: str) -> None:
        """Initialize decoder with validated function definitions."""
        with open(functions_def_path, "r", encoding="utf-8") as f:
            raw_functions: Any = json.load(f)

        if not isinstance(raw_functions, list) or not raw_functions:
            raise ValueError(
                "Functions definition file must contain a non-empty list."
            )

        self.functions: List[FunctionDefinition] = [
            FunctionDefinition(**fn) for fn in raw_functions
        ]
        self.functions_by_name: Dict[str, FunctionDefinition] = {
            fn.name: fn for fn in self.functions
        }

        self.model = Small_LLM_Model()
        self.vocab: Dict[int, str] = self._load_vocab()
        self.decoded_vocab: Dict[int, str] = {
            tid: self.model.decode([tid])
            for tid in self.vocab
            if tid < 151643
        }
        self.string_tokens: List[int] = self._get_string_tokens()
        self.number_tokens: List[int] = self._get_number_tokens(
            allow_float=True
        )
        self.integer_tokens: List[int] = self._get_number_tokens(
            allow_float=False
        )

    def _load_vocab(self) -> Dict[int, str]:
        """Load token ID to string mapping from model vocabulary."""
        vocab_path = self.model.get_path_to_vocab_file()
        with open(vocab_path, "r", encoding="utf-8") as f:
            raw_vocab: Dict[str, Any] = json.load(f)

        first_key = next(iter(raw_vocab.keys()))
        if isinstance(first_key, str) and not first_key.isdigit():
            return {int(v): str(k) for k, v in raw_vocab.items()}
        return {int(k): str(v) for k, v in raw_vocab.items()}

    def _encode_clean(self, text: str) -> List[int]:
        """Encode text into a flat Python List[int] without special tokens."""
        encoded: Any = self.model.encode(text)
        tokens: List[int]

        if hasattr(encoded, "tolist"):
            raw: Any = encoded.tolist()
            if isinstance(raw, list) and raw and isinstance(raw[0], list):
                tokens = [int(t) for t in raw[0]]
            elif isinstance(raw, list):
                tokens = [int(t) for t in raw]
            else:
                tokens = [int(raw)]
        else:
            tokens = [int(t) for t in encoded]

        return [t for t in tokens if t < 151643]

    def _get_string_tokens(self) -> List[int]:
        """Filter safe tokens for JSON string values."""
        allowed: List[int] = []
        for tid, decoded in self.decoded_vocab.items():
            if not decoded:
                continue
            if any(ord(ch) < 32 for ch in decoded):
                continue
            allowed.append(tid)
        return allowed

    def _get_number_tokens(self, allow_float: bool) -> List[int]:
        """Filter tokens containing only valid numeric characters."""
        valid_chars = set("0123456789-")
        if allow_float:
            valid_chars.add(".")

        allowed: List[int] = []
        for tid, decoded in self.decoded_vocab.items():
            if not decoded or not all(c in valid_chars for c in decoded):
                continue
            if decoded.count("-") > 1 or (
                "-" in decoded and decoded[0] != "-"
            ):
                continue
            if decoded.count(".") > 1:
                continue
            allowed.append(tid)
        return allowed

    def _select_from_candidates(
        self,
        current_ids: List[int],
        candidates: Dict[str, List[int]],
    ) -> str:
        """Select one key from candidates using constrained prefix decoding."""
        step = 0
        active = dict(candidates)

        while len(active) > 1:
            logits = self.model.get_logits_from_input_ids(current_ids)
            next_tokens = {
                toks[step] for toks in active.values() if step < len(toks)
            }
            if not next_tokens:
                break

            best_token = max(next_tokens, key=lambda t: logits[t])
            current_ids.append(best_token)
            active = {
                key: toks
                for key, toks in active.items()
                if step < len(toks) and toks[step] == best_token
            }
            step += 1

        return next(iter(active.keys()))

    def predict_function_name(self, user_prompt: str) -> str:
        """Select function name using token-by-token prefix tree."""
        summary = "\n".join(
            f"- {fn.name}: {fn.description}" for fn in self.functions
        )
        prompt_text = (
            "Given the user request, identify the best function to call.\n"
            f"Available functions:\n{summary}\n\n"
            f'User request: "{user_prompt}"\n'
            "Selected function name:"
        )
        current_ids = self._encode_clean(prompt_text)
        candidates: Dict[str, List[int]] = {
            fn.name: self._encode_clean(f" {fn.name}\n")
            for fn in self.functions
        }
        return self._select_from_candidates(current_ids, candidates)

    def _generate_enum_value(
        self,
        current_ids: List[int],
        allowed_values: List[Any],
    ) -> ParamValue:
        """Restrict generation to predefined enum values."""
        serialized_map: Dict[str, ParamValue] = {
            json.dumps(val): val for val in allowed_values
            if isinstance(val, (str, str, float, bool))
        }
        candidates: Dict[str, List[int]] = {
            key: self._encode_clean(key) for key in serialized_map
        }
        chosen_key = self._select_from_candidates(current_ids, candidates)
        return serialized_map[chosen_key]

    def _generate_string_value(self, current_ids: List[int]) -> str:
        """Generate JSON string value until unescaped closing quote."""
        current_ids.extend(self._encode_clean('"'))
        start_len = len(current_ids)
        raw = ""

        for _ in range(100):
            logits = self.model.get_logits_from_input_ids(current_ids)
            best_token = max(self.string_tokens, key=lambda t: logits[t])
            piece = self.decoded_vocab.get(best_token, "")
            raw += piece
            current_ids.append(best_token)

            escaped = False
            end_idx = -1
            for i, ch in enumerate(raw):
                if escaped:
                    escaped = False
                    continue
                if ch == "\\":
                    escaped = True
                elif ch == '"':
                    end_idx = i
                    break

            if end_idx != -1:
                raw = raw[:end_idx]
                del current_ids[start_len:]
                current_ids.extend(self._encode_clean(f'{raw}"'))
                break
            # REALIZAR MAIS TESTES NESSE TRECHO!!!!!!
            if "\\\\" in raw or '\\"' in raw:
            try:
                decoded_val: Any = json.loads(f'"{raw}"')
                return str(decoded_val)
            except json.JSONDecodeError:
                pass
        return raw.replace('\\"', '"')
        # -----------------------------------------------

        try:
            decoded_val: Any = json.loads(f'"{raw}"')
            return str(decoded_val)
        except json.JSONDecodeError:
            return raw

    def _generate_number_value(
        self,
        current_ids: List[int],
        is_float: bool,
    ) -> ParamValue:
        """Generate valid int or float until delimiter token is chosen."""
        base_tokens = self.number_tokens if is_float else self.integer_tokens
        delimiters = self._encode_clean(",") + self._encode_clean("}")
        raw_num = ""

        for step in range(20):
            valid_pool: List[int] = []
            for tid in base_tokens:
                tok = self.decoded_vocab[tid]
                if step > 0 and "-" in tok:
                    continue
                if "." in tok and ("." in raw_num or not is_float):
                    continue
                valid_pool.append(tid)

            can_stop = bool(raw_num) and raw_num[-1].isdigit()
            pool = valid_pool + delimiters if can_stop else valid_pool
            if not pool:
                break

            logits = self.model.get_logits_from_input_ids(current_ids)
            best_token = max(pool, key=lambda t: logits[t])

            if best_token in delimiters:
                break

            raw_num += self.decoded_vocab[best_token]
            current_ids.append(best_token)

        try:
            return float(raw_num) if is_float else int(raw_num)
        except ValueError:
            return 0.0 if is_float else 0

    def _generate_boolean_value(self, current_ids: List[int]) -> bool:
        """Force strict choice between true and false tokens."""
        options = {
            True: self._encode_clean("true"),
            False: self._encode_clean("false"),
        }
        logits = self.model.get_logits_from_input_ids(current_ids)
        best_bool = max(options.keys(), key=lambda b: logits[options[b][0]])
        current_ids.extend(options[best_bool])
        return best_bool

    def predict(self, user_prompt: str) -> FunctionCallOutput:
        """Run full constrained decoding pipeline and return typed output."""
        fn_name = self.predict_function_name(user_prompt)
        fn_def = self.functions_by_name[fn_name]
       params_desc = "\n".join(
            f"- {name} ({schema.type}): {schema.description or ''}"
            for name, schema in fn_def.parameters.items()
        )
        safe_prompt = json.dumps(user_prompt, ensure_ascii=False)

        context_text = (
            "Extract exact argument values from the user request as JSON.\n"
            "Rules:\n"
            "- Use real values from the request, never type names.\n"
            "- Copy literal text and templates verbatim; stop immediately "
            "at the end of the target text.\n"
            "- Preserve exact letter casing and escape inner quotes as \\\".\n"
            "- For regex arguments, write a general character pattern "
            "(e.g. \\\\d+), not a single literal match.\n"
            "- For replacement text, use a single replacement character "
            "or word without duplicating symbols.\n"
            f"Function: {fn_name}\n"
            f"Description: {fn_def.description}\n"
            f"Parameters:\n{params_desc}\n"
            f"User request: {safe_prompt}\n"
            "Arguments JSON:\n{"
        )
        current_ids = self._encode_clean(context_text)
        extracted: Dict[str, ParamValue] = {}

        items = list(fn_def.parameters.items())
        for idx, (param_name, schema) in enumerate(items):
            current_ids.extend(self._encode_clean(f'"{param_name}": '))

            enum_values = getattr(schema, "enum", None)
            if enum_values:
                val: ParamValue = self._generate_enum_value(
                    current_ids, list(enum_values)
                )
            elif schema.type == "integer":
                val = self._generate_number_value(
                    current_ids, is_float=False
                )
            elif schema.type == "number":
                val = self._generate_number_value(
                    current_ids, is_float=True
                )
            elif schema.type == "boolean":
                val = self._generate_boolean_value(current_ids)
            else:
                val = self._generate_string_value(current_ids)

            extracted[param_name] = val
            sep = ", " if idx < len(items) - 1 else "}"
            current_ids.extend(self._encode_clean(sep))

        if not items:
            current_ids.extend(self._encode_clean("}"))

        result = FunctionCallOutput(
            prompt=user_prompt,
            name=fn_name,
            parameters=extracted,
        )
        if hasattr(result, "normalize"):
            result.normalize(fn_def)
        return result
