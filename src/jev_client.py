import json

import requests
from langfuse.decorators import langfuse_context, observe

import api_cache
from models import JevAnswer

_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL_ID = "jev-1.14.0"
_JEV_USD_PER_M_INPUT = 0.042


# Usage and cost for Langfuse, because Jev is not in Langfuse's price list yet.
def _usage(input_tokens, output_tokens):
    cost = input_tokens * _JEV_USD_PER_M_INPUT / 1_000_000
    return {
        "input": input_tokens,
        "output": output_tokens,
        "unit": "TOKENS",
        "inputCost": cost,
        "outputCost": 0.0,
        "totalCost": cost,
    }


# Return the label chances from a Jev answer, or None when the field is missing.
def _parse_probabilities(answer):
    probabilities = answer.get("probabilities")
    if not probabilities:
        return None
    result = {}
    for option, chance in probabilities.items():
        result[option] = float(chance)
    return result


# Turn one raw Jev answer into a JevAnswer.
def _parse_answer(key, answer):
    kind = answer.get("type")
    if kind == "noul":
        yes_chance = float(answer["noul"])
        confidence = yes_chance if yes_chance >= 0.5 else 1.0 - yes_chance
        return JevAnswer(key=key, kind="noul", value=yes_chance >= 0.5, confidence=confidence)
    if kind == "choice":
        return JevAnswer(
            key=key,
            kind="choice",
            value=answer["choice"],
            confidence=float(answer["confidence"]),
            probabilities=_parse_probabilities(answer),
        )
    if kind == "score":
        return JevAnswer(
            key=key,
            kind="score",
            value=float(answer["score"]),
            confidence=float(answer["confidence"]),
            probabilities=_parse_probabilities(answer),
        )
    raise ValueError(f"Jev answer for {key!r} unknown type: {kind!r}")


# Build the request for Jev from the text and the list of questions.
def build_request(state, questions):
    request = {"state": state, "model": JEV_MODEL_ID, "questions": {}}
    for question in questions:
        request["questions"][question.key] = {
            "type": question.kind,
            "instructions": question.instructions,
            "criteria": question.criteria,
        }
    return request


# Connection to Jev. Keeps the API token and the time limit of each request.
class JevClient:
    # Remember the token and the time limit.
    def __init__(self, api_token, timeout=30.0):
        self.api_token = api_token
        self.timeout = timeout

    # Send questions to the Jev API and return the answers. The call is traced in Langfuse.
    # salt: separates repeated calls that must stay independent. stage: the name shown in Langfuse.
    @observe(as_type="generation", name="jev-evaluate")
    def evaluate(self, state, questions, stage="jev", salt=""):
        payload = build_request(state, questions)
        langfuse_context.update_current_observation(
            name=f"jev-{stage}",
            model=JEV_MODEL_ID,
            input={
                "state": state,
                "questions": {question.key: question.instructions for question in questions},
            },
            metadata={"stage": stage},
        )

        cache_key = api_cache.make_key("jev", payload, salt)
        saved_answer = api_cache.get("jev", cache_key)
        if saved_answer is not None:
            answers = [JevAnswer(**answer) for answer in saved_answer["answers"]]
            langfuse_context.update_current_observation(
                output=[answer.model_dump() for answer in answers],
                usage=_usage(0, 0),
                metadata={"stage": stage, "cached": True},
            )
            return answers
        if api_cache.offline():
            raise RuntimeError(f"offline mode: no cached Jev response for stage {stage}")

        try:
            response = requests.post(
                _ENDPOINT,
                json=payload,
                headers={"Authorization": f"Bearer {self.api_token}"},
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as error:
            langfuse_context.update_current_observation(level="ERROR", status_message=str(error))
            raise

        answers = []
        for key, answer_data in data["answers"].items():
            answers.append(_parse_answer(key, answer_data))

        # Use the token count from the API. Without it, guess about 4 characters per token.
        usage = data.get("usage") or {}
        input_tokens = usage.get("input_tokens") or usage.get("prompt_tokens")
        output_tokens = usage.get("output_tokens") or usage.get("completion_tokens") or 0
        is_estimated = not input_tokens
        input_tokens = input_tokens or len(json.dumps(payload)) // 4
        langfuse_context.update_current_observation(
            model=data.get("model", JEV_MODEL_ID),
            output=[answer.model_dump() for answer in answers],
            usage=_usage(input_tokens, output_tokens),
            metadata={"stage": stage, "cached": False, "tokens_estimated": is_estimated},
        )
        api_cache.put("jev", cache_key, {"answers": [answer.model_dump() for answer in answers]})
        return answers
