import asyncio
import re
from typing import Dict, List
from app.core.recovery.errors import AgentError, ErrorType
from app.core.recovery.model_recovery.model_errors import ModelError
from app.core.recovery.model_recovery.model_oom import OOMSignalExtractor

class ErrorClassifier:
    """
    Phân loại Exception thành ErrorType dựa trên:
        1. Nếu là AgentError hoặc ModelError con → lấy trực tiếp .error_type
        2. HTTP status code (httpx, requests, aiohttp)
        3. Message pattern (fallback)
        4. Built-in exception types
    """

    HTTP_STATUS_MAP: Dict[int, ErrorType] = {
        400: ErrorType.INVALID_INPUT,
        401: ErrorType.AUTH_EXPIRED,
        403: ErrorType.PERMISSION,
        404: ErrorType.TOOL_NOT_FOUND,
        408: ErrorType.TIMEOUT,
        409: ErrorType.INVALID_INPUT,
        422: ErrorType.INVALID_INPUT,
        429: ErrorType.RATE_LIMIT,
        500: ErrorType.SERVER_ERROR,
        502: ErrorType.SERVER_ERROR,
        503: ErrorType.SERVICE_DOWN,
        504: ErrorType.TIMEOUT,
    }
    OOM_EXIT_CODES = frozenset({137, -9})
    MESSAGE_PATTERNS: List[tuple] = [
        # --- Model / Hardware specific patterns ---
        (re.compile(
            r"context (?:length|window) (?:exceeded|too long|overflow)"
            r"|maximum context (?:length|window)"
            r"|prompt is too long"
            r"|input (?:is )?too long"
            r"|input length exceeds"
            r"|too many (?:input )?tokens"
            r"|reduce the length of the (?:messages|prompt)"
            r"|tokens? \d+.*?>\s*max(?:imum)?[_ ](?:tokens|context)",
            re.I,
        ), ErrorType.CONTEXT_LENGTH_EXCEEDED),
        (re.compile(r"embedding (?:dimension|dim|size) (?:mismatch|does not match|expected)"
                    r"|mismatched (?:embedding|vector) (?:dim|size|dimension)"
                    r"|expected (?:dim|dimension) \d+[, ]+got \d+"
                    r"|(?:dimension|dim) \d+ (?:!=|vs\.?) \d+"
                    r"|cannot reshape array of size \d+ into shape"
                    r"|vectors? (?:dim|dimension) mismatch"
                    r"|index was built with dim \d+.*?(?:query|search) dim \d+",
                    re.I,), ErrorType.EMBEDDING_DIMENSION_MISMATCH),
        (re.compile(r"(?:fail(?:ed)?|cannot|can't|unable) to load (?:model|tokenizer|weights|checkpoint)"
                    r"|(?:failed|cannot|can't) load tokenizer"
                    r"|error (?:loading|reading) (?:safetensors|pytorch_model|\.bin|\.gguf)"
                    r"|invalid safetensors (?:header|format|metadata)"
                    r"|corrupt(?:ed)? (?:safetensors|checkpoint|weights)"
                    r"|(?:model|weights|checkpoint) (?:not found|does not exist|is missing)"
                    r"|unsupported model (?:format|architecture)"
                    r"|OOMKilled.*(?:load|model)"   # k8s kill do OOM khi load
                    r"|(?:No such file).*(?:pytorch_model|safetensors|model\.bin)"
                    r"|state_dict.*(?:mismatch|missing keys)",
                    re.I,), ErrorType.MODEL_LOAD_FAILED),
        

        # standard API
        (re.compile(r"rate.?limit|too many requests|quota", re.I),      ErrorType.RATE_LIMIT),
        (re.compile(r"timeout|timed out", re.I),                        ErrorType.TIMEOUT),
        (re.compile(r"connection|network|dns|unreachable", re.I),       ErrorType.CONNECTION),
        (re.compile(r"unauthor|invalid.?token|expired.?token", re.I),   ErrorType.AUTH_INVALID),
        (re.compile(r"permission|forbidden|access denied", re.I),       ErrorType.PERMISSION),
        (re.compile(r"not found|does not exist", re.I),                 ErrorType.TOOL_NOT_FOUND),
        (re.compile(r"invalid.?argument|missing.?field|validation", re.I), ErrorType.INVALID_INPUT),
        (re.compile(r"empty|no result|not found in", re.I),             ErrorType.EMPTY_RESULT),
        (re.compile(r"ambiguous|unclear|not specific", re.I),           ErrorType.AMBIGUOUS),
    ]
    def __init__(self):
        self.oom_extractor = OOMSignalExtractor()

    def classify(self, error: Exception) -> ErrorType:
        # 1. Error with original wrapped exception
        if hasattr(error, "original") and getattr(error, "original", None) is not None:
            return self.classify(getattr(error, "original"))

        # 2. AgentError / ModelError → lấy trực tiếp
        if isinstance(error, (AgentError, ModelError)):
            return error.error_type

        # 3. HTTP status code trên exception
        status = getattr(error, "status_code", None) or getattr(error, "status", None)
        if isinstance(status, int) and status in self.HTTP_STATUS_MAP:
            return self.HTTP_STATUS_MAP[status]

        # 4. HTTP status code trên response
        response = getattr(error, "response", None)
        if response is not None:
            resp_status = getattr(response, "status_code", None)
            if isinstance(resp_status, int) and resp_status in self.HTTP_STATUS_MAP:
                return self.HTTP_STATUS_MAP[resp_status]

        # 5. Built-in
        if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
            return ErrorType.TIMEOUT
        if isinstance(error, ConnectionError):
            return ErrorType.CONNECTION
        if isinstance(error, (ValueError, TypeError)):
            return ErrorType.INVALID_INPUT
        if isinstance(error, (KeyError, IndexError)):
            return ErrorType.SCHEMA_MISMATCH
        
        if type(error).__name__ == "OutOfMemoryError":
            return ErrorType.MODEL_OUT_OF_MEMORY

        returncode = getattr(error, "returncode", None)
        if returncode in self.OOM_EXIT_CODES:
            return ErrorType.MODEL_OUT_OF_MEMORY

        # 6. Message pattern
        msg = str(error)
        combined = f"{type(error).__name__} {msg}"

        if self.oom_extractor.extract_from_text(combined).is_oom:
            return ErrorType.MODEL_OUT_OF_MEMORY
        for pattern, etype in self.MESSAGE_PATTERNS:
            if pattern.search(msg):
                return etype

        return ErrorType.UNKNOWN
