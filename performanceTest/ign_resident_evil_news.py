import asyncio
import json
import operator
from typing import Annotated, List, Literal, TypedDict

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from playwright.async_api import Page, async_playwright

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

load_dotenv()

MODEL_NAME = "gpt-5-nano"
START_URL = "https://www.ign.com/uk"
TASK = (
    "On IGN UK, find the most recent articles related to Resident Evil. "
    "Return the top 5 Resident Evil related results with title, URL, and published date if shown."
)


def extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "svg", "path"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    return " ".join(text.split())


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    step_count: int
    next_action: dict
    final_answer: str
    token_log: Annotated[List[dict], operator.add]
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int


class BrowserAgent:
    def __init__(self, page: Page):
        self.page = page
        self.model = ChatOpenAI(model=MODEL_NAME, temperature=0).bind(
            response_format={"type": "json_object"}
        )
        self.system_prompt = (
            "You are an autonomous browser agent. Use the page to complete the task. "
            "Respond ONLY with a JSON object: {thought, action, selector, value, answer}. "
            "When you have the results, set action=finish and answer to a JSON array of objects "
            "with keys: title, url, published."
        )

    async def call_agent(self, state: AgentState):
        print(f"\n--- Step {state['step_count'] + 1} ---")
        html = await self.page.content()
        page_text = extract_text(html)
        observation = (
            f"Current page text (truncated):\n{page_text[:20000]}\n\n"
            f"Task: {TASK}\n"
            "What is your next move?"
        )

        messages = [
            SystemMessage(content=self.system_prompt),
            *state["messages"],
            HumanMessage(content=observation),
        ]

        print("Asking Agent...")
        response = await self.model.ainvoke(messages)
        content = response.content
        print(f"Agent Response: {content}")

        usage = {}
        if hasattr(response, "response_metadata"):
            usage = response.response_metadata.get("token_usage", {}) or {}
        if not usage and hasattr(response, "usage_metadata"):
            usage = response.usage_metadata or {}

        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)

        step_tokens = {
            "step": state["step_count"] + 1,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
        print(f"Tokens this step: {step_tokens}")

        try:
            decision = json.loads(content)
        except json.JSONDecodeError:
            decision = {"action": "wait", "thought": "Invalid JSON"}

        return {
            "messages": [HumanMessage(content=observation), AIMessage(content=content)],
            "next_action": decision,
            "step_count": state["step_count"] + 1,
            "token_log": [step_tokens],
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + prompt_tokens,
            "total_completion_tokens": state.get("total_completion_tokens", 0) + completion_tokens,
            "total_tokens": state.get("total_tokens", 0) + total_tokens,
        }

    async def execute_action(self, state: AgentState):
        decision = state["next_action"]
        action = decision.get("action")
        selector = decision.get("selector")
        value = decision.get("value")

        if action == "finish":
            print(f"\nSUCCESS: {decision.get('answer')}")
            return {"final_answer": decision.get("answer")}

        if action == "click":
            print(f"Clicking: {selector}")
            try:
                await self.page.click(selector, timeout=3000)
            except Exception:
                try:
                    text_target = selector or ""
                    if text_target.startswith("text="):
                        text_target = text_target.replace("text=", "").strip().strip("\"").strip("'")
                    await self.page.get_by_text(text_target, exact=False).first.click(timeout=3000)
                except Exception as e:
                    print(f"Click failed: {e}")

        elif action == "type":
            print(f"Typing '{value}' into {selector}")
            try:
                await self.page.fill(selector, value)
                await self.page.keyboard.press("Enter")
            except Exception as e:
                print(f"Type failed: {e}")
                try:
                    await self.page.get_by_role("searchbox").first.fill(value)
                    await self.page.keyboard.press("Enter")
                    return {}
                except Exception:
                    pass
                try:
                    await self.page.locator("input[type='search']").first.fill(value)
                    await self.page.keyboard.press("Enter")
                    return {}
                except Exception as e2:
                    print(f"Type fallback failed: {e2}")

        elif action == "navigate":
            target = value or START_URL
            print(f"Navigating to {target}")
            try:
                await self.page.goto(target, wait_until="domcontentloaded", timeout=30000)
            except Exception as e:
                print(f"Navigation failed: {e}")

        elif action == "wait":
            await asyncio.sleep(2)

        await asyncio.sleep(2)
        return {}

    def should_continue(self, state: AgentState) -> Literal["execute_action", END]:
        if state.get("final_answer"):
            return END
        if state["step_count"] >= 18:
            print("Max steps reached.")
            return END
        return "execute_action"


async def main() -> None:
    async with async_playwright() as p:
        browser = await p.chromium.connect("ws://localhost:3000")
        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/129.0.0.0 Safari/537.36"
            ),
            locale="en-GB",
            timezone_id="Europe/London",
        )
        page = await context.new_page()
        await page.goto(START_URL, wait_until="domcontentloaded")

        agent = BrowserAgent(page)

        graph = StateGraph(AgentState)
        graph.add_node("agent", agent.call_agent)
        graph.add_node("execute_action", agent.execute_action)
        graph.set_entry_point("agent")
        graph.add_edge("execute_action", "agent")
        graph.add_conditional_edges(
            "agent",
            agent.should_continue,
            {"execute_action": "execute_action", END: END},
        )

        app = graph.compile()
        initial_state: AgentState = {
            "messages": [],
            "step_count": 0,
            "next_action": {},
            "final_answer": "",
            "token_log": [],
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
        }

        print("Starting LangGraph agent...")
        final_state = await app.ainvoke(initial_state)
        token_log = final_state.get("token_log", [])
        print("\nToken Usage Summary:")
        for entry in token_log:
            print(entry)
        print("Total prompt tokens:", final_state.get("total_prompt_tokens", 0))
        print("Total completion tokens:", final_state.get("total_completion_tokens", 0))
        print("Total tokens:", final_state.get("total_tokens", 0))
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
