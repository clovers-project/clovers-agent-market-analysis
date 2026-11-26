import httpx
from clovers_agent.api import retry_request, OpenAIAPI
from clovers_agent.utils import deep_add

from typing import cast, TypedDict, Literal


class InputTextContext(TypedDict):
    type: Literal["input_text"]
    text: str


class InputImageContext(TypedDict):
    type: Literal["input_image"]
    image_url: str


type InputContext = InputTextContext | InputImageContext


class OutputTextContext(TypedDict):
    type: Literal["output_text"]
    text: str


class OutputMassage(TypedDict):
    type: Literal["message"]
    role: str
    content: list[OutputTextContext]


class Response(TypedDict):
    usage: dict[str, int]
    output: list[OutputMassage]


class ResponseAPI:
    def __init__(self, async_client: httpx.AsyncClient, api: OpenAIAPI) -> None:
        self.async_client = async_client
        self.url = api.url.replace("/chat/completions", "/responses")
        self.model = api.model
        self.headers = api.headers

    async def call_api(
        self,
        system_prompt: str,
        input_items: list[InputContext] | str,
        usage_counter: dict,
    ) -> str:
        payload = {
            "instructions": system_prompt,
            "model": self.model,
            "input": input_items,
            "tools": [{"type": "web_search"}],
        }
        response = await retry_request(
            self.async_client.post,
            self.url,
            headers=self.headers,
            json=payload,
            timeout=600,
        )
        data = cast(Response, response.json())
        if "usage" in data:
            deep_add(usage_counter, {self.model: data["usage"]})
        text = []
        for message in data["output"]:
            if message.get("type") == "message":
                for item in message.get("content"):
                    if item.get("type") == "output_text":
                        text.append(item["text"])
        if not text:
            raise ValueError(f"API returned an invalid response: {response.text}")
        return "".join(text)
