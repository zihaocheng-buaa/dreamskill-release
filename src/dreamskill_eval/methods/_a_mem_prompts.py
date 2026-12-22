"""A-MEM prompts and output formats adapted from memory_layer.py and test_advanced.py.
WujiangXu/A-mem, revision f9a173dec325d84fcc97e7828775c7b241c33466.

MIT License

Copyright (c) 2025 Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao Tan, Yongfeng Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from typing import Any

import json_repair
from jsonschema import Draft202012Validator

from ..method import Resources
from ..models import InvalidOutput

QUERY = """Given the following question, generate several keywords, using 'cosmos' as the separator.

                Question: {question}

                Format your response as a JSON object with a "keywords" field containing the selected text.\x20

                Example response format:
                {{"keywords": "keyword1, keyword2, keyword3"}}"""

ANALYSIS = """Generate a structured analysis of the following content by:
            1. Identifying the most salient keywords (focus on nouns, verbs, and key concepts)
            2. Extracting core themes and contextual elements
            3. Creating relevant categorical tags

            Format the response as a JSON object:
            {
                "keywords": [
                    // several specific, distinct keywords that capture key concepts and terminology
                    // Order from most to least important
                    // Don't include keywords that are the name of the speaker or time
                    // At least three keywords, but don't be too redundant.
                ],
                "context":\x20
                    // one sentence summarizing:
                    // - Main topic/domain
                    // - Key arguments/points
                    // - Intended audience/purpose
                ,
                "tags": [
                    // several broad categories/themes for classification
                    // Include domain, format, and type tags
                    // At least three tags, but don't be too redundant.
                ]
            }

            Content for analysis:
            """

EVOLUTION = """
                                You are an AI memory evolution agent responsible for managing and evolving a knowledge base.
                                Analyze the the new memory note according to keywords and context, also with their several nearest neighbors memory.
                                Make decisions about its evolution. \x20

                                The new memory context:
                                {context}
                                content: {content}
                                keywords: {keywords}

                                The nearest neighbors memories:
                                {nearest_neighbors_memories}

                                Based on this information, determine:
                                1. Should this memory be evolved? Consider its relationships with other memories.
                                2. What specific actions should be taken (strengthen, update_neighbor)?
                                   2.1 If choose to strengthen the connection, which memory should it be connected to? Can you give the updated tags of this memory?
                                   2.2 If choose to update_neighbor, you can update the context and tags of these memories based on the understanding of these memories. If the context and the tags are not updated, the new context and tags should be the same as the original ones. Generate the new context and tags in the sequential order of the input neighbors.
                                Tags should be determined by the content of these characteristic of these memories, which can be used to retrieve them later and categorize them.
                                Note that the length of new_tags_neighborhood must equal the number of input neighbors, and the length of new_context_neighborhood must equal the number of input neighbors.
                                The number of neighbors is {neighbor_number}.
                                Return your decision in JSON format with the following structure:
                                {{
                                    "should_evolve": True or False,
                                    "actions": ["strengthen", "update_neighbor"],
                                    "suggested_connections": ["neighbor_memory_ids"],
                                    "tags_to_update": ["tag_1",..."tag_n"],\x20
                                    "new_context_neighborhood": ["new context",...,"new context"],
                                    "new_tags_neighborhood": [["tag_1",...,"tag_n"],...["tag_1",...,"tag_n"]],
                                }}
                                """

_TEXT = {"type": "string"}
_STRINGS = {"type": "array", "items": _TEXT}
_FIELDS = {
    "a_mem_query": {"keywords": _TEXT},
    "a_mem_analysis": {"keywords": _STRINGS, "context": _TEXT, "tags": _STRINGS},
    "a_mem_evolution": {
        "should_evolve": {"type": "boolean"},
        "actions": _STRINGS,
        "suggested_connections": {"type": "array", "items": {"type": "integer"}},
        "tags_to_update": _STRINGS,
        "new_context_neighborhood": _STRINGS,
        "new_tags_neighborhood": {"type": "array", "items": _STRINGS},
    },
}


async def generate(resources: Resources, role: str, prompt: str) -> dict[str, Any]:
    """Send the author's strict request and reject invalid decisions before indexing."""
    fields = _FIELDS[role]
    schema = {
        "type": "object", "properties": fields,
        "required": list(fields), "additionalProperties": False,
    }
    return await resources.model.parsed(
        role, [
            {"role": "system", "content": "You must respond with a JSON object."},
            {"role": "user", "content": prompt},
        ],
        lambda text: _parse(role, schema, text),
        response_format={"type": "json_schema", "json_schema": {"name": "response", "schema": schema, "strict": True}},
    )


def _parse(role, schema, response):
    parsed = json_repair.loads(response)
    if role == "a_mem_evolution" and isinstance(parsed, dict):
        required = ["should_evolve"]
        if parsed.get("should_evolve") is True:
            required.append("actions")
            actions = parsed.get("actions")
            if isinstance(actions, list) and "strengthen" in actions:
                required.extend(("suggested_connections", "tags_to_update"))
            if isinstance(actions, list) and "update_neighbor" in actions:
                required.extend(("new_context_neighborhood", "new_tags_neighborhood"))
        else:
            parsed.setdefault("actions", [])
        links = parsed.get("suggested_connections")
        if isinstance(links, list):
            parsed["suggested_connections"] = [
                int(i) if isinstance(i, str) and i.strip().isdecimal() else i for i in links
            ]
        schema = {**schema, "required": required}
    error = next(Draft202012Validator(schema).iter_errors(parsed), None)
    if error is not None:
        instruction = f"Correct the JSON at {error.json_path} to satisfy the schema's {error.validator} rule."
        if error.validator == "required":
            instruction = f"Include all required fields at {error.json_path}: {', '.join(error.validator_value)}."
        elif error.validator == "type":
            instruction = f"Use the schema type {error.validator_value} at {error.json_path}."
        raise InvalidOutput(
            f"{role} {error.json_path} ({error.validator}): {error.message}", raw_text=response,
            retry_feedback=instruction,
        )
    if role == "a_mem_query" and not parsed["keywords"].strip():
        raise ValueError("A-MEM query is empty")
    if role == "a_mem_analysis" and not parsed["context"].strip():
        raise ValueError("A-MEM analysis has no context")
    if role == "a_mem_evolution" and set(parsed["actions"]) - {"strengthen", "update_neighbor"}:
        raise ValueError(f"Unknown A-MEM evolution action in {parsed['actions']!r}")
    return parsed
