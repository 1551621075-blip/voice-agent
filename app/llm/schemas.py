"""JSON schemas passed to LLMs as response_schema."""

SEMANTIC_SCHEMA = {
    "type": "object",
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["idx", "keyword", "mentioned",
                             "confidence", "evidence"],
                "properties": {
                    "idx": {"type": "integer"},
                    "keyword": {"type": "string"},
                    "mentioned": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["seg_idx", "quote", "reason"],
                            "properties": {
                                "seg_idx": {"type": "integer"},
                                "quote": {"type": "string"},
                                "reason": {"type": "string"},
                            },
                        },
                    },
                },
            },
        }
    },
}

TRANSLATE_SCHEMA = {
    "type": "object",
    "required": ["translations"],
    "properties": {
        "translations": {
            "type": "array",
            "items": {"type": "string"},
        }
    },
}
